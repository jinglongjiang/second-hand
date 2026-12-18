#!/usr/bin/env python3
"""q1nav 统一监控 + 自动挡 (替代 watch_oppseeds.sh / watch_extras.sh / gov_local.sh / gov_4090.sh)。
前台单进程:  python3 watch_all.py            (自己 nice 19; 出现唤醒条件时一次性打印并 exit 0)
             python3 watch_all.py --once     (只读: 探测一轮并打印状态, 不调速/不合并/不起片, 不退出循环语义)
             python3 watch_all.py --selftest (用假目录/假数据自测)
进程判断只用 PID 文件 + /proc (不用 pgrep/grep)。负载超线不算错误, 交给调速。
状态文件 watch_all.state.json 记录已合并场景/已通知/已起评测, 重启不重复唤醒 (删除请用户自己做, 或改名)。"""
import csv, json, os, shlex, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE.parent
STATE_F = HERE / 'watch_all.state.json'
MERGED_LOCAL = HERE / 'sicnav-merged'
SIC_DIR = '/path/to/work/q1nav/opponents/eval/sicnav-6x100-1217'
PAIRED = Q / 'opponents' / 'paired_sicnav.py'
EVAL_CMD_F = HERE / 'oppeval-cmd.json'   # 已验证评测命令模板; 不存在 => 不自动起, 唤醒主会话
POLL, STALE = 300, 120 * 60              # SICNav 每局约 10-20 分钟, 已见单局步耗时和 51 分钟; 120 分钟 > 2x
SHARDS = [dict(n=0, scenes=['y05_v15', 'y05_v0518']), dict(n=1, scenes=['y0_v15', 'y05_vmix']),
          dict(n=2, scenes=['y1_v15']), dict(n=3, scenes=['y05_v05'])]
SCENES = [s for sh in SHARDS for s in sh['scenes']]
HOSTS = ['local', '4090', 'school', 'laptop']
SSH = ['ssh', '-oControlPath=none', '-oBatchMode=yes', '-oConnectTimeout=10', '-oServerAliveInterval=15', '-oServerAliveCountMax=2']
# host: (max load1, min MemAvail GiB, max GPU used GiB, min root free GiB, max slices)
GATE = {'local': (14, 6, 9.5, 0, 99), '4090': (6.5, 8, 20, 3.5, 99), 'school': (11, 6, None, 0, 99), 'laptop': (4.5, 3.5, None, 0, 2)}
# 调速: 被暂停的是 gpid (实际工作进程); ppid 用来确认没认错进程
GOV = {'local': dict(hi=14.5, lo=13.0, pids=[(3021950, 3021944, None), (3175797, 3175796, None)]),
       '4090': dict(hi=6.8, lo=4.8, pids=[])}
GPID = {('local', 'mprgl_s46'): 3021950, ('local', 'sgd3qn_s45_fix'): 3175797}

PROBE = r'''
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path
def read(p, tail=None):
    try:
        with open(str(p), 'rb') as f:
            if tail:
                f.seek(0, 2); f.seek(max(0, f.tell() - tail))
            return f.read().decode(errors='replace')
    except OSError:
        return ''
def pstat(pid):
    s = read('/proc/%s/stat' % pid).rsplit(')', 1)[-1].split() if str(pid).isdigit() else []
    return s if len(s) >= 20 else []
BAD = re.compile(r'Traceback \(most recent call last\)|\bnan\b', re.I)
def tail20(*ps): return '\n'.join(x + '\n' + '\n'.join(read(x, 200000).splitlines()[-20:]) for x in ps if read(x, 1000))
def mt(ps):
    m = []
    for p in ps:
        try: m.append(os.stat(str(p)).st_mtime)
        except OSError: pass
    return max(m) if m else 0
def job(j):
    pid = read(j['pid_file']).strip(); s = pstat(pid)
    alive = bool(s) and s[0] not in 'ZX' and (not j.get('PID') or pid == str(j['PID'])) and (not j.get('start_ticks') or s[19] == j['start_ticks'])
    if not alive and not read(j['done']).strip(): time.sleep(.3)
    rc = read(j['done']).strip()
    files = [j[k] for k in ('log', 'stdout') if j.get(k)]
    txt = [read(f, 5000000) for f in files]
    g = j.get('gpid'); gs = pstat(g)[0] if g and pstat(g) else (s[0] if s else '')
    train = [m for t in txt for m in re.findall(r'TRAIN in episode (\d+)', t)]
    val = re.findall(r'VAL\s+in episode .*', txt[0]) if txt else []
    r = dict(alive=alive, rc=rc, paused=(gs == 'T'), trace=any(BAD.search(t) for t in txt),
             age=time.time() - mt(files + [j['pid_file']]), train=int(train[-1]) + 1 if train else 0,
             val=val[-1][:120] if val else '', mism=(txt[0].count('MISMATCH ') if txt else 0),
             have={f: os.path.exists(f) for f in j.get('files', [])})
    if r['trace'] or (rc and rc != '0') or (not alive and not rc): r['tail'] = tail20(*files)
    return r
def gov(g, load5, act):
    out = []
    for pid, ppid, ticks in g['pids']:
        s = pstat(pid)
        if not s or s[0] in 'ZX' or os.stat('/proc/%d' % pid).st_uid != os.getuid(): continue
        if (ppid and int(s[1]) != ppid) or (ticks and s[19] != ticks): out.append('%d identity mismatch' % pid); continue
        if s[0] != 'T' and load5 > g['hi']: sig, w = 19, 'STOP'
        elif s[0] == 'T' and load5 < g['lo']: sig, w = 18, 'CONT'
        else: continue
        if act: os.kill(pid, sig)
        out.append('%s %d load5=%.2f%s' % (w, pid, load5, '' if act else ' (dry)'))
    return out
def sicnav(c):
    D = Path(c['dir']); res = {}
    for sh in c['shards']:
        n = sh['n']; b = 'shard%db' % n; B = D / b
        pid = read(D / (b + '.pid')).strip(); s = pstat(pid)
        cmd = read('/proc/%s/cmdline' % pid).replace('\0', ' ') if s else ''
        alive = bool(s) and s[0] not in 'ZX' and b in cmd
        if not alive and not read(D / (b + '.done')).strip(): time.sleep(.3)
        rc = read(D / (b + '.done')).strip()
        logs = [D / (b + '.log')] + sorted(B.glob('a*.log'))
        bad = [str(p) for p in logs if BAD.search(read(p, 3000000)) and 'school resource gate' not in read(p, 3000000)]
        mtime = mt(logs + list(B.glob('a*/*.jsonl')) + [D / (b + '.pid')])
        r = dict(alive=alive, rc=rc, paused=(s[0] == 'T') if s else False, age=time.time() - mtime, trace=bool(bad),
                 scenes={})
        if bad or (rc and rc != '0') or (not alive and not rc): r['tail'] = tail20(*(bad or [str(D / (b + '.log')), str(logs[-1])]))
        for sc in sh['scenes']:
            lines = []
            for f in [D / ('shard%d' % n) / (sc + '.jsonl')] + sorted(B.glob('a*/%s.jsonl' % sc)):
                for l in read(f).splitlines():
                    try: lines.append((json.loads(l)['case'], l))
                    except Exception: pass
            e = dict(n=len(lines), cases=len({x[0] for x in lines}))
            if len(lines) >= 100 and sc not in c['merged']: e['raw'] = [x[1] for x in lines]
            r['scenes'][sc] = e
        res[n] = r
    return res
def run(c):
    l = os.getloadavg(); mem = int(next(x for x in read('/proc/meminfo').splitlines() if x.startswith('MemAvailable:')).split()[1]) / 2**20
    o = dict(load=[round(x, 2) for x in l], load5=read('/proc/loadavg').split()[1], mem=round(mem, 2), root=round(shutil.disk_usage('/').free / 2**30, 2), gpu=None)
    o['load5'] = float(o['load5'])
    try:
        o['gpu'] = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).split()[0])
    except Exception: pass
    o['jobs'] = {j['name']: job(j) for j in c['jobs']}
    o['gov'] = gov(c['gov'], o['load5'], c['act']) if c.get('gov') else []
    if c.get('sicnav'): o['sicnav'] = sicnav(c['sicnav'])
    print('@@' + json.dumps(o))
'''


def sh(host, script, inp=None, timeout=120):
    cmd = (['bash', '-s'] if host == 'local' else SSH + [host, 'bash', '-s'])
    return subprocess.run(cmd, input=script if inp is None else inp, capture_output=True, text=True, timeout=timeout)


def probe(host, cfg):
    cfg = dict(cfg, host=host)
    src = PROBE + '\nrun(json.loads(%r))\n' % json.dumps(cfg)
    cmd = ['nice', '-n', '19', 'python3', '-c', 'import sys; exec(sys.stdin.read())']
    cmd = cmd if host == 'local' else SSH + [host] + [' '.join(map(shlex.quote, cmd))]
    p = subprocess.run(cmd, input=src, capture_output=True, text=True, timeout=180)
    line = [l for l in p.stdout.splitlines() if l.startswith('@@')]
    if not line:
        raise RuntimeError('probe failed rc=%s %s' % (p.returncode, p.stderr[-300:]))
    return json.loads(line[0][2:])


def judge(name, j, r, paused_at, now=None):
    """-> (state, [error reasons]).  暂停的片不算过期; 过期计时从最后一次见到暂停起算."""
    now = now or time.time()
    errs = []
    if r['trace']: errs.append('Traceback/NaN')
    review = r['rc'] == '2' and j.get('kind') == 'extras' and name.startswith('replay') and r['mism'] > 0
    if r['rc'] and r['rc'] != '0' and not review: errs.append('exit=' + r['rc'])
    if not r['rc'] and not r['alive']: errs.append('进程已死且无 .done')
    if r['paused'] and r['alive']: paused_at[name] = now
    age = min(r['age'], now - paused_at[name]) if name in paused_at else r['age']
    if r['alive'] and not r['rc'] and not r['paused'] and age > STALE: errs.append('日志 %d 分钟未更新' % (age // 60))
    if errs: return 'ERROR', errs
    if review: return 'REVIEW', []
    if r['rc'] == '0': return 'DONE', []
    return ('PAUSED' if r['paused'] else 'RUN'), []


def merge_lines(scene, lines):
    """-> ('incomplete'|'ok'|'error', msg, sorted lines). 条数>=100 才判; 必须恰为 20000-20099 不重不漏."""
    recs = sorted(((json.loads(l)['case'], l) for l in lines), key=lambda x: x[0])
    if len(recs) < 100: return 'incomplete', '%s 仅 %d 条' % (scene, len(recs)), None
    cs = [c for c, _ in recs]
    if cs != list(range(20000, 20100)):
        dup = sorted({c for c in cs if cs.count(c) > 1}); miss = sorted(set(range(20000, 20100)) - set(cs))
        return 'error', '%s 合并核对失败: 重复 %s 缺 %s 越界 %s' % (scene, dup[:10], miss[:10], [c for c in cs if not 20000 <= c < 20100][:10]), None
    return 'ok', '', [l for _, l in recs]


def write_remote(scene, lines, ts):
    d, t = shlex.quote(SIC_DIR + '/merged'), shlex.quote(SIC_DIR + '/merged/' + scene + '.jsonl')
    cmd = SSH + ['school', 'mkdir -p %s && { [ ! -e %s ] || mv %s %s.old-%s; } && cat > %s && wc -l < %s' % (d, t, t, t, ts, t, t)]
    p = subprocess.run(cmd, input='\n'.join(lines) + '\n', capture_output=True, text=True, timeout=120)
    if p.returncode or p.stdout.strip() != '100': raise RuntimeError('学校机写 merged 失败: %s %s' % (p.stdout, p.stderr[-200:]))


def save_merged(scene, lines, remote=True):
    ts = time.strftime('%m%d%H%M%S')
    f = MERGED_LOCAL / 'shardM' / (scene + '.jsonl')
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists(): f.rename(str(f) + '.old-' + ts)
    f.write_text('\n'.join(lines) + '\n')
    if remote: write_remote(scene, lines, ts)


def run_paired(d):
    py = sys.executable
    p = subprocess.run([py, str(PAIRED), str(d)], capture_output=True, text=True, timeout=600, cwd=str(PAIRED.parent))
    return p.returncode, p.stdout + p.stderr[-1500:]


def load_jobs():
    jobs = []
    for f, kind in (('oppseeds-jobs.txt', 'train'), ('extras-jobs.txt', 'extras')):
        for r in csv.DictReader(open(HERE / f), delimiter='\t'):
            if not r['PID'].isdigit() or r['machine'].startswith('#'): continue
            m = r['machine'] if kind == 'train' else r['machine']
            if kind == 'train':
                name = Path(r['directory']).name
                j = dict(name=name, kind=kind, host=m, PID=r['PID'], pid_file=r['pid_file'], log=r['log'], stdout=r['stdout'], done=r['done'],
                         start_ticks=r['start_ticks'], files=[r['directory'] + '/best_val.pth'], dir=r['directory'])
            else:
                j = dict(name=r['shard'], kind=kind, host=m, PID=r['PID'], pid_file=r['pid_file'], log=r['log'], done=r['done'], start_ticks=r['start_ticks'])
            if (m, j['name']) in GPID: j['gpid'] = GPID[(m, j['name'])]
            jobs.append(j)
    return jobs


def load_state():
    try: return json.loads(STATE_F.read_text())
    except (OSError, ValueError): return dict(merged=[], stats=False, noeval=False, evals={}, reported=[])


def eval_templates():
    try:
        t = json.loads(EVAL_CMD_F.read_text())
        return t if t.get('verified_source') and isinstance(t.get('cmd'), dict) else None
    except (OSError, ValueError): return None


def gate_ok(host, snap, nslices, last_launch):
    mx, mem, gpu, root, cap = GATE[host]
    s = snap.get(host)
    if not s: return False, 'no snapshot'
    why = [w for w, bad in (('load1 %.1f>%s' % (s['load'][0], mx), s['load'][0] > mx), ('mem %.1f<%s' % (s['mem'], mem), s['mem'] < mem),
           ('gpu %s>%s' % (s['gpu'], gpu), bool(gpu and s['gpu'] and s['gpu'] > gpu * 1024)), ('root %.1f<%s' % (s['root'], root), s['root'] < root),
           ('slices %d>=%d' % (nslices, cap), nslices >= cap), ('stagger', time.time() - last_launch.get(host, 0) < 15)) if bad]
    return not why, ','.join(why)


def launch(host, name, cmdline, cwd, out, env_cmd_wrapper=None):
    """起评测片: nice 19, 写 PID/done/log; 返回可监控的 job dict."""
    pid_f, done_f, log_f = out + '.pid', out + '.done', out + '.log'
    inner = 'nice -n 19 ' + cmdline + ' > %s 2>&1; echo $? > %s' % (shlex.quote(log_f), shlex.quote(done_f))
    script = 'cd %s && mkdir -p %s || exit 1; setsid nohup bash -c %s >/dev/null 2>&1 & echo $! > %s; sleep 0.2; cat %s' % (
        shlex.quote(cwd), shlex.quote(os.path.dirname(out)), shlex.quote(inner), shlex.quote(pid_f), shlex.quote(pid_f))
    p = sh(host, script)
    pid = p.stdout.strip()
    if p.returncode or not pid.isdigit(): raise RuntimeError('launch failed: %s %s' % (p.stdout, p.stderr[-200:]))
    return dict(name=name, kind='eval', host=host, PID=pid, pid_file=pid_f, log=log_f, done=done_f)


def round_(jobs, state, act, paused_at, last_launch, fails):
    """一轮: 探测四机 -> 调速(act) -> 判定 -> 自动挡. 返回 dict(report pieces, wake reasons)."""
    allj = jobs + list(state['evals'].values())
    snap, res, rows, why, info = {}, {}, [], [], []
    for h in HOSTS:
        cfg = dict(jobs=[j for j in allj if j['host'] == h], act=act)
        if h in GOV: cfg['gov'] = GOV[h]
        if h == 'school': cfg['sicnav'] = dict(dir=SIC_DIR, shards=SHARDS, merged=state['merged'])
        try:
            res[h] = probe(h, cfg); fails[h] = 0; snap[h] = res[h]
        except Exception as e:
            fails[h] = fails.get(h, 0) + 1
            info.append('%s 探测失败(%d/3): %s' % (h, fails[h], str(e)[:120]))
            if fails[h] >= 3: why.append('%s 连续 3 次 ssh/探测失败' % h)
    for r in res.values():
        info += r['gov']
    jstate = {}
    for j in allj:
        r = res.get(j['host'], {}).get('jobs', {}).get(j['name'])
        if r is None: rows.append((j, 'UNKNOWN', r)); continue
        st, errs = judge(j['name'], j, r, paused_at)
        jstate[j['name']] = st
        rows.append((j, st, r))
        why += ['%s %s: %s' % (j['host'], j['name'], e) for e in errs]
    sic = res.get('school', {}).get('sicnav')
    tails = []
    if sic:
        for sh_ in SHARDS:
            r = sic[str(sh_['n'])]; b = 'shard%db' % sh_['n']
            st, errs = judge(b, dict(kind='sicnav'), r, paused_at)
            r['_state'] = st
            why += ['school %s: %s' % (b, e) for e in errs]
            if errs and r.get('tail'): tails.append(r['tail'])
            if r['rc'] == '0':
                for sc in sh_['scenes']:
                    if sc not in state['merged'] and r['scenes'][sc]['n'] < 100: why.append('school %s done=0 但 %s 仅 %d 条' % (b, sc, r['scenes'][sc]['n']))
    for j, st, r in rows:
        if st == 'ERROR' and r and r.get('tail'): tails.append(r['tail'])
    # 自动挡 a) SICNav 合并
    stats_txt = ''
    if sic:
        for sh_ in SHARDS:
            for sc in sh_['scenes']:
                raw = sic[str(sh_['n'])]['scenes'][sc].get('raw')
                if raw is None or sc in state['merged']: continue
                k, msg, lines = merge_lines(sc, raw)
                if k == 'error': why.append(msg)
                elif k == 'ok' and act:
                    save_merged(sc, lines); state['merged'].append(sc); info.append('合并 %s 完成 (100 局)' % sc)
        if act and len(state['merged']) == len(SCENES) and not state['stats']:
            rc, stats_txt = run_paired(MERGED_LOCAL)
            (HERE / 'sicnav-paired.txt').write_text(stats_txt)
            if rc: why.append('paired_sicnav.py 失败 rc=%d' % rc)
            else: state['stats'] = True
    # 自动挡 b) 对手训练评测
    tmpl = eval_templates()
    for j, st, r in rows:
        if j['kind'] != 'train' or st != 'DONE' or j['name'] in state['evals'] or not act: continue
        opp = 'mprgl' if j['name'].startswith('mprgl') else 'sgd3qn'
        w = j['dir'] + '/best_val.pth'
        if not tmpl or opp not in tmpl['cmd']:
            if not state['noeval']:
                state['noeval'] = True
                why.append('对手训练 %s 已完成, 但缺少已验证的评测命令 (%s 不存在或无 %s 项, 需含 verified_source 与 cmd.{mprgl,sgd3qn} 模板); 未自动起评测' % (EVAL_CMD_F.name, EVAL_CMD_F.name, opp))
            continue
        if not r['have'].get(w): why.append('%s 缺 %s, 无法起评测' % (j['name'], w)); continue
        n = sum(1 for e in state['evals'].values() if e['host'] == j['host'] and jstate.get(e['name']) in ('RUN', 'PAUSED'))
        ok, g = gate_ok(j['host'], snap, n, last_launch)
        if not ok: info.append('评测 %s 待起, 红线未过: %s' % (j['name'], g)); continue
        home = '/path/to/work/q1nav/opponents' if j['host'] == 'local' else '/path/to/work'
        out = j['dir'] + '_eval/run'
        ej = launch(j['host'], 'eval_' + j['name'], tmpl['cmd'][opp].format(w=w, out=out + '_out', seed=j['name'].split('_s')[1][:2]), home, out)
        state['evals'][j['name']] = ej; last_launch[j['host']] = time.time(); info.append('起评测 %s PID %s' % (ej['name'], ej['PID']))
    # 批次完成
    done = lambda names: bool(names) and all(jstate.get(n) in ('DONE', 'REVIEW') for n in names)
    tr = [j['name'] for j in jobs if j['kind'] == 'train']; ex = [j['name'] for j in jobs if j['kind'] == 'extras']
    batches = {'opp': done(tr) and (state['noeval'] or (len(state['evals']) == len(tr) and all(jstate.get(e['name']) == 'DONE' for e in state['evals'].values()))),
               'extras': done(ex), 'sicnav': state['stats']}
    for b, ok in batches.items():
        if ok and b not in state['reported']:
            why.append('批次完成: ' + b);
            if act: state['reported'].append(b)
    return dict(why=why, rows=rows, sic=sic, snap=snap, res=res, info=info, tails=tails, stats=stats_txt, state=state, batches=batches)


def report(R, why_head):
    out = [time.strftime('%F %T') + ' ' + why_head]
    out.append('-- 对手训练 / extras / 评测')
    for j, st, r in R['rows']:
        x = '' if not r else ' age=%dm%s%s' % (r['age'] // 60, ' TRAIN=%d' % r['train'] if j['kind'] == 'train' else '', (' ' + r['val']) if r['val'] else '')
        if r and j['name'].startswith('replay'): x += ' mismatches=%d' % r['mism']
        out.append('%-6s %-14s %-7s%s' % (j['host'], j['name'], st, x))
    out.append('-- SICNav 续跑 (merged=%s stats=%s)' % (','.join(R['state']['merged']) or '-', R['state']['stats']))
    for sh_ in SHARDS if R['sic'] else []:
        r = R['sic'][str(sh_['n'])]
        out.append('shard%db %-7s age=%dm ' % (sh_['n'], r['_state'], r['age'] // 60) + ' '.join('%s=%d/100(uniq %d)' % (s, e['n'], e['cases']) for s, e in r['scenes'].items()))
    out += ['-- 提示'] + R['info']
    if R['stats']: out += ['-- 配对统计', R['stats']]
    for t in R['tails']: out += ['-- 日志末尾 20 行', t]
    out.append('-- 机器')
    for h in HOSTS:
        s = R['snap'].get(h)
        out.append('%-6s ' % h + ('不可用' if not s else 'load %s mem_avail=%.1fG root_free=%.1fG gpu_used=%s' % (s['load'], s['mem'], s['root'], '%sMiB' % s['gpu'] if s['gpu'] is not None else '-')))
    return '\n'.join(out)


def main(argv):
    if argv[:1] == ['--selftest']: return selftest()
    os.nice(max(0, 19 - os.nice(0)))
    once = '--once' in argv
    jobs = load_jobs(); state = load_state()
    paused_at, last_launch, fails = {}, {}, {}
    start = time.time()
    while True:
        R = round_(jobs, state, not once, paused_at, last_launch, fails)
        if not once: STATE_F.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        if once:
            print(report(R, '[once] 只读; 若正式运行将唤醒: ' + ('; '.join(R['why']) or '无')))
            return 0
        if R['why']:
            print(report(R, '唤醒原因: ' + '; '.join(R['why']))); return 0
        time.sleep(POLL)


def selftest():
    import tempfile, signal, random
    global STALE
    T = Path(tempfile.mkdtemp(prefix='watch_all_test_', dir='/path/to/work'))
    def mk(name, log='', rc=None, pid=None, kind='train', age=0, ticks=None):
        j = dict(name=name, kind=kind, host='local', pid_file=str(T / (name + '.pid')), log=str(T / (name + '.log')), done=str(T / (name + '.done')))
        Path(j['log']).write_text(log); os.utime(j['log'], (time.time() - age, time.time() - age))
        if pid:
            Path(j['pid_file']).write_text(str(pid)); j['PID'] = str(pid)
            os.utime(j['pid_file'], (time.time() - age, time.time() - age))
        if rc is not None: Path(j['done']).write_text(str(rc))
        return j
    def check(js):
        r = probe('local', dict(jobs=js, act=False))['jobs']; pa = {}
        return {j['name']: judge(j['name'], j, r[j['name']], pa) for j in js}, r
    sl = subprocess.Popen(['sleep', '600']); sl2 = subprocess.Popen(['sleep', '600']); dead = subprocess.Popen(['true']); dead.wait()
    try:
        ok = mk('ok', 'TRAIN in episode 3 x\n', pid=sl.pid)
        dd = mk('dead', pid=dead.pid)
        tb = mk('tb', 'Traceback (most recent call last)\n', pid=sl.pid)
        nn = mk('nan', 'loss nan\n', pid=sl.pid)
        old = mk('stale', 'x\n', pid=sl.pid, age=STALE + 600)
        rc1 = mk('rc1', '', rc=1)
        rc0 = mk('rc0', '', rc=0)
        os.kill(sl2.pid, signal.SIGSTOP); time.sleep(.2)
        ps = mk('paused', 'x\n', pid=sl2.pid, age=STALE + 600)
        out, _ = check([ok, dd, tb, nn, old, rc1, rc0, ps])
        for k, v in out.items(): print('selftest', k, v)
        exp = dict(ok='RUN', dead='ERROR', tb='ERROR', nan='ERROR', stale='ERROR', rc1='ERROR', rc0='DONE', paused='PAUSED')
        assert {k: v[0] for k, v in out.items()} == exp, out
        assert '无 .done' in out['dead'][1][0] and '未更新' in out['stale'][1][0] and 'exit=1' in out['rc1'][1][0]
        # 暂停后恢复: 过期计时从恢复前最后一次暂停起算, 不立刻判过期
        pa = {}; r = check([ps])[1]['paused']; judge('paused', ps, r, pa)
        os.kill(sl2.pid, signal.SIGCONT); time.sleep(.2)
        r = probe('local', dict(jobs=[ps], act=False))['jobs']['paused']
        assert judge('paused', ps, r, pa)[0] == 'RUN'
        print('selftest 暂停->恢复 不误判过期 OK')
        # 调速: 假进程, 阈值取当前 load5 两侧
        l5 = float(open('/proc/loadavg').read().split()[1]); sp = subprocess.Popen(['sleep', '600'])
        g = lambda hi, lo: dict(jobs=[], act=True, gov=dict(hi=hi, lo=lo, pids=[(sp.pid, os.getpid(), None)]))
        st = lambda: open('/proc/%d/stat' % sp.pid).read().rsplit(')', 1)[1].split()[0]
        a = probe('local', g(l5 - 1, l5 - 2))['gov']; time.sleep(.2); assert st() == 'T' and a[0].startswith('STOP'), a
        a = probe('local', g(l5 + 5, l5 + 1))['gov']; time.sleep(.2); assert st() == 'S' and a[0].startswith('CONT'), a
        a = probe('local', dict(jobs=[], act=True, gov=dict(hi=0, lo=0, pids=[(sp.pid, 1, None)])))['gov']; assert 'mismatch' in a[0] and st() == 'S', a
        print('selftest 调速 STOP/CONT/身份校验 OK', a)
        sp.kill()
        # 合并: 正常 / 缺 case / 重复
        mkl = lambda cs: [json.dumps(dict(case=c, outcome='success')) for c in cs]
        full = list(range(20000, 20100)); random.shuffle(full)
        k, m, L = merge_lines('s', mkl(full)); assert k == 'ok' and [json.loads(x)['case'] for x in L] == sorted(full)
        k, m, _ = merge_lines('s', mkl(full[:99])); assert k == 'incomplete', k
        k, m, _ = merge_lines('s', mkl(full[:99] + [20100])); assert k == 'error' and '缺' in m, m
        k, m, _ = merge_lines('s', mkl(full[:99] + [full[0]])); assert k == 'error' and '重复' in m, m
        print('selftest 合并 正常/缺/重复 OK:', m)
        # 合并写文件(只写本地) + 配对统计流水线 (数据取 L2-B 文件前 100 局, 仅测流程)
        global MERGED_LOCAL
        MERGED_LOCAL = T / 'merged'
        for sc in SCENES:
            src = Path('/path/to/work/q1nav/arch/B2/v2/eval_sgel2b') / (sc + '.jsonl')
            ls = [l for l in src.read_text().splitlines() if 20000 <= json.loads(l)['case'] < 20100]
            k, m, L = merge_lines(sc, ls); assert k == 'ok', m
            save_merged(sc, L, remote=False)
        rc, txt = run_paired(MERGED_LOCAL); assert rc == 0 and 'n=100' in txt, txt[-500:]
        print('selftest 配对统计流水线 OK (假 SICNav 数据=L2-B, 仅验证脚本能跑)')
        # 起片: 假命令, 本机, 带红线/错峰
        j = launch('local', 'eval_fake', 'bash -c "sleep 1; echo hi"', str(T), str(T / 'ev' / 'run'))
        time.sleep(2.5); r = probe('local', dict(jobs=[j], act=False))['jobs']['eval_fake']
        assert judge('eval_fake', j, r, {})[0] == 'DONE', r
        snapx = dict(local=dict(load=[1, 1, 1], mem=20, gpu=100, root=50))
        assert gate_ok('local', snapx, 0, {})[0] and not gate_ok('local', snapx, 0, {'local': time.time()})[0]
        assert not gate_ok('local', dict(local=dict(load=[13, 1, 1], mem=20, gpu=100, root=50)), 0, {})[0]
        assert not gate_ok('laptop', dict(laptop=dict(load=[1, 1, 1], mem=20, gpu=None, root=50)), 2, {})[0]
        print('selftest 起片(nice19+pid+done) 与红线/错峰 OK')
    finally:
        for p in (sl, sl2): p.kill()
    print('SELFTEST ALL OK', T)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
