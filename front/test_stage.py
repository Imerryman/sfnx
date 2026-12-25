"""The paired launcher, with CPU executables that model only the observable SHM handshake."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from unittest.mock import patch
import urllib.request

import pytest

from front import server as S


STUB = r'''#!/usr/bin/env python3
import json, os, pathlib, sys, time
role = pathlib.Path(sys.argv[0]).name
root = pathlib.Path(os.environ['STUB_ROOT'])
pair = os.environ.get('FNX_PIPE_ID')
p = pathlib.Path(os.environ.get('FNX_PIPE_SHM', str(root / 'unused')))
(root / (role + '.json')).write_text(json.dumps(dict(argv=sys.argv[1:], env=dict(os.environ),
    pid=os.getpid(), cpus=sorted(os.sched_getaffinity(0)), stale=p.exists())))
print(role + ' log', file=sys.stderr, flush=True)
if role == 'stage':
    for _ in range(1000):
        if p.exists() and p.read_text() == pair:
            (root / 'attached').write_text(pair)
            break
        time.sleep(.01)
    else:
        sys.exit(9)
    if os.environ.get('DIE_LOADING'):
        sys.exit(4)
    while True:
        time.sleep(.05)
else:
    if pair:
        # The stage must have executed before the engine can finish loading.
        for _ in range(1000):
            if (root / 'stage.json').exists():
                break
            time.sleep(.01)
        p.write_text(pair)
        for _ in range(1000):
            if (root / 'attached').exists() and (root / 'attached').read_text() == pair:
                break
            time.sleep(.01)
        else:
            sys.exit(8)
    if os.environ.get('HOLD_READY'):
        time.sleep(5)
    print('INFO turn=248045' + os.environ.get('INFO_MORE', ''), flush=True)
    print('READY 4096 stop', flush=True)
    for line in sys.stdin:
        if line.strip() == 'QUIT':
            break
        if line.startswith('GEN ') and not os.environ.get('DEAF'):
            print('DONE 0 0 0', flush=True)
'''


def wait_for(fn):
    for _ in range(300):
        if fn():
            return
        time.sleep(.02)
    raise AssertionError('deadline waiting for paired processes')


@pytest.fixture
def setup(tmp_path):
    for name in ('engine', 'stage'):
        p = tmp_path / name
        p.write_text(STUB)
        p.chmod(0o755)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cfg = dict(exe=str(tmp_path / 'engine'), args=['--native', 'model.gguf'], cwd=str(tmp_path),
               gpu=[0, 1, 2, 3], log=str(tmp_path / 'engine.log'), env={'STUB_ROOT': str(tmp_path), 'FIRST_ONLY': 'yes'})
    cfg['stage'] = dict(exe='stage', args=['--native', 'model.gguf', '--mtp', 'draft'], split=34,
                        gpu=[4, 5], env={'STUB_ROOT': str(tmp_path), 'LAST_ONLY': 'yes'},
                        cpus=str(min(os.sched_getaffinity(0))))
    return tmp_path, port, cfg


def launch(cfg, port):
    return S.StagedEngine(cfg['exe'], S.engine_args(cfg), cwd=cfg['cwd'], log=cfg['log'],
                          env=S.child_env(cfg), stage=cfg['stage'], port=port, lib_dirs=cfg.get('lib_dirs'))


def test_pair_start_health_logs_restart_and_stale_file(setup):
    root, port, cfg = setup
    pipe = Path(f'/dev/shm/sfnx-pipe-{port}')
    pipe.write_text('stale header')
    with patch.object(S, 'popen', wraps=S.popen) as spawn:
        engine = launch(cfg, port)
    assert [Path(call.args[0][0]).name for call in spawn.call_args_list] == ['stage', 'engine']
    svc = S.Service(engine, S.ByteTokenizer(), S.ChatTemplate(S.ROOT / 'front/chat_template.jinja'))
    http = S.serve(svc, port=0)
    try:
        def health():
            with urllib.request.urlopen(f'http://127.0.0.1:{http.server_port}/health') as r:
                return json.load(r)['loaded']
        assert health()
        first = json.loads((root / 'engine.json').read_text())
        last = json.loads((root / 'stage.json').read_text())
        assert last['stale'] is False
        assert first['argv'] == ['--serve', '--native', 'model.gguf']
        assert last['argv'] == ['model.gguf', 'draft']
        for row, layers, gpus in ((first, '0,34', '0,1,2,3'), (last, '34,48', '4,5')):
            assert row['env']['FNX_LAYERS'] == layers
            assert row['env']['CUDA_VISIBLE_DEVICES'] == gpus
            assert row['env']['FNX_PIPE_SHM'] == str(pipe)
        assert last['cpus'] == [int(cfg['stage']['cpus'])]
        assert 'FIRST_ONLY' not in last['env'] and 'LAST_ONLY' not in first['env']
        old_id = first['env']['FNX_PIPE_ID']
        assert old_id == last['env']['FNX_PIPE_ID']
        engine.close()
        assert not health()
        assert not pipe.exists()
        engine.restart()
        assert health()
        assert json.loads((root / 'engine.json').read_text())['env']['FNX_PIPE_ID'] != old_id
        text = (root / 'engine.log').read_text()
        assert 'engine log' in text and '[stage] stage log' in text
    finally:
        http.shutdown()
        http.server_close()
        engine.close()
    assert not pipe.exists()


@pytest.mark.parametrize('side', ['engine', 'stage'])
def test_either_death_stops_sibling_and_refuses_local_restart(setup, side):
    root, port, cfg = setup
    engine = launch(cfg, port)
    try:
        victim = engine.proc if side == 'engine' else engine.stage_proc
        other = engine.stage_proc if side == 'engine' else engine.proc
        victim.kill()
        wait_for(lambda: engine.pair_failed and other.poll() is not None)
        assert not engine.alive()
        with pytest.raises(S.EngineDied, match='stopping the staged pair'):
            engine.restart()
    finally:
        engine.close()


def test_stage_death_during_loading_cleans_pair(setup):
    root, port, cfg = setup
    cfg['stage']['env']['DIE_LOADING'] = '1'
    cfg['env']['HOLD_READY'] = '1'
    with patch.object(S, 'ENGINE_READY_S', 3):
        with pytest.raises(S.EngineDied):
            launch(cfg, port)
    assert not Path(f'/dev/shm/sfnx-pipe-{port}').exists()
    for side in ('engine', 'stage'):
        pid = json.loads((root / (side + '.json')).read_text())['pid']
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_without_stage_command_and_environment_are_unchanged(setup):
    root, port, cfg = setup
    cfg.pop('stage')
    env = S.child_env(cfg)
    with patch.object(S, 'popen', wraps=S.popen) as spawn:
        engine = S.StrataEngine(cfg['exe'], S.engine_args(cfg), cwd=cfg['cwd'], log=cfg['log'], env=env)
    try:
        args, kw = spawn.call_args
        assert args == ([cfg['exe'], '--serve', '--native', 'model.gguf'],)
        assert kw == dict(cwd=cfg['cwd'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=engine.log, text=True, encoding='utf-8', bufsize=1, env=env)
        assert not any(k in env for k in ('FNX_LAYERS', 'FNX_PIPE_SHM', 'FNX_PIPE_ID'))
    finally:
        engine.close()


@pytest.mark.parametrize('change,why', [
    ({'exe': 'missing'}, 'stage.exe'), ({'split': 0}, '1..47'), ({'split': 48}, '1..47'),
    ({'split': True}, '1..47'), ({'gpu': [3, 4]}, 'disjoint'), ({'gpu': []}, 'disjoint'),
    ({'args': ['--native', 'different.gguf']}, 'same model'), ({'args': []}, '--native'),
    ({'env': []}, 'stage.env'), ({'cpus': '2-1'}, 'stage.cpus'),
])
def test_invalid_stage(setup, change, why):
    root, port, cfg = setup
    cfg['stage'].update(change)
    with pytest.raises(SystemExit, match=why):
        S.check_stage(cfg)


def test_stage_keys_and_valid_config(setup):
    root, port, cfg = setup
    S.check_config_keys(cfg, 'test')
    S.check_stage(cfg)
    cfg['stage']['typo'] = 1
    with pytest.raises(SystemExit, match='stage.typo'):
        S.check_config_keys(cfg, 'test')
    cfg['stage'] = None
    with pytest.raises(SystemExit, match='must be an object'):
        S.check_config_keys(cfg, 'test')


@pytest.mark.parametrize('side', ['engine', 'stage', 'silent'])
def test_front_exits_nonzero_on_either_child_death(setup, side):
    root, port, cfg = setup
    if side == 'silent':        # the front's own doing: an engine deaf to its request, and the config's limit
        cfg['env'].update(INFO_MORE=' batch_slots=2 line=1', DEAF='1')
        cfg.update(parallel=2, engine_silence_s=.5, stream_silence_s=30)
    tok = root / 'tok'
    tok.mkdir()
    (tok / 'vocab.json').write_text('{}')
    (tok / 'chat_template.jinja').write_text((S.ROOT / 'front/chat_template.jinja').read_text())
    cfg.update(tokenizer=str(tok), port=port)
    config = root / 'config.json'
    config.write_text(json.dumps(cfg))
    script = ('from front import server as S; S.ByteTokenizer.ids={}; '
              'S.load_tokenizer=lambda p: S.ByteTokenizer(); '
              'S.check_pack_ids=lambda *a: None; '
              f'raise SystemExit(S.main(["--engine", "sfnx", "--config", {str(config)!r}]))')
    with (root / 'front.log').open('w') as log:
        front = subprocess.Popen([sys.executable, '-c', script], cwd=S.ROOT, stdout=log, stderr=log)
        try:
            def loaded():
                if front.poll() is not None:
                    raise AssertionError((root / 'front.log').read_text())
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=.1) as r:
                        return json.load(r)['loaded']
                except OSError:
                    return False
            wait_for(loaded)
            rows = {s: json.loads((root / (s + '.json')).read_text()) for s in ('engine', 'stage')}
            if side == 'silent':
                body = json.dumps(dict(messages=[dict(role='user', content='hello')], max_tokens=9)).encode()
                with pytest.raises(OSError):    # refused, or cut off as the front ends
                    urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body,
                                                                  {'Content-Type': 'application/json'}), timeout=20)
            else:
                os.kill(rows[side]['pid'], signal.SIGKILL)
            assert front.wait(timeout=10) != 0
            for log_of in ('engine', 'front'):          # what it was at, and why the pair ends
                assert ('said nothing for' in (root / (log_of + '.log')).read_text()) == (side == 'silent'), log_of
            assert ('"stream_silence_s": 30 counts as 300' in (root / 'front.log').read_text()) == (side == 'silent')
            for row in rows.values():
                with pytest.raises(ProcessLookupError):
                    os.kill(row['pid'], 0)
            assert not Path(f'/dev/shm/sfnx-pipe-{port}').exists()
        finally:
            if front.poll() is None:
                front.terminate()
                front.wait(timeout=10)


def test_a_first_stage_that_falls_silent_ends_the_pair(setup):
    root, port, cfg = setup
    cfg['env']['INFO_MORE'] = ' batch_slots=2'
    cfg['parallel'] = 2
    with patch.object(S.StrataEngine, 'batch_silence_s', .5):
        engine = launch(cfg, port)
        try:
            pids = [engine.proc.pid, engine.stage_proc.pid]
            time.sleep(1)
            assert engine.alive()                       # nothing asked of it
            engine.proc.kill = engine.proc.terminate = lambda: None     # stuck in its driver: it does not go
            engine._send('BGEN 0 5 1,2,3')              # the stand-in answers GEN alone
            wait_for(lambda: engine.pair_failed and engine.stage_proc.poll() is not None)
            assert engine.proc.poll() is None and not engine.alive()
            text = (root / 'engine.log').read_text()
            assert 'slot 0: a prompt of 3 tokens, 0 read' in text
            assert all(f'process {pid}: 1 thread(s)' in text for pid in pids)
            with pytest.raises(S.EngineDied, match='said nothing for .* stopping the staged pair'):
                engine.restart()
        finally:
            engine.close()


def test_stage_cpus_outside_container_uses_allowed_cpus(setup, capsys):
    root, port, cfg = setup
    cfg['stage']['cpus'] = '1048575'
    engine = launch(cfg, port)
    try:
        assert engine.alive()
        row = json.loads((root / 'stage.json').read_text())
        assert row['cpus'] == sorted(os.sched_getaffinity(0))
        assert 'outside container affinity' in capsys.readouterr().err
    finally:
        engine.close()


def test_failed_deliberate_reload_is_fatal_for_pair(setup):
    root, port, cfg = setup
    engine = launch(cfg, port)
    try:
        cfg['stage']['env']['DIE_LOADING'] = '1'
        engine.spawn[4]['HOLD_READY'] = '1'
        with patch.object(S, 'ENGINE_READY_S', 3):
            with pytest.raises(S.EngineDied):
                engine.restart()
        assert engine.pair_failed
        assert not engine.alive()
        assert not Path(f'/dev/shm/sfnx-pipe-{port}').exists()
    finally:
        engine.close()


def test_auto_ff_budget_uses_effective_engine_context_and_lanes(setup):
    root, port, cfg = setup
    cfg['args'] += ['--max-context', '4096', '--max-context', '8192']      # (the last one counts, as in the engine)
    cfg['parallel'] = 6
    cfg['stage']['env'].update(FNX_MAX_CTX='1', FNX_LANES='1')
    engine = launch(cfg, port)
    try:
        for name in ('stage', 'engine'):
            env = json.loads((root / (name + '.json')).read_text())['env']
            assert env['FNX_MAX_CTX'] == '8192'
            assert env['FNX_LANES'] == '6'
    finally:
        engine.close()


def test_stage_uses_common_library_dirs_with_its_own_env(setup):
    root, port, cfg = setup
    lib = root / 'lib'
    lib.mkdir()
    cfg['lib_dirs'] = [str(lib)]
    engine = launch(cfg, port)
    try:
        for name in ('engine', 'stage'):
            env = json.loads((root / (name + '.json')).read_text())['env']
            assert env['LD_LIBRARY_PATH'].split(os.pathsep)[0] == str(lib)
    finally:
        engine.close()


@pytest.mark.parametrize('side', ['engine', 'stage'])
def test_death_before_watcher_tick_is_fatal_to_restart(setup, side):
    import threading
    root, port, cfg = setup
    release = threading.Event()
    with patch.object(S.StagedEngine, '_watch_pair', lambda self: release.wait(5)):
        engine = launch(cfg, port)
    try:
        victim = engine.proc if side == 'engine' else engine.stage_proc
        victim.kill()
        victim.wait(timeout=2)
        assert engine.pair_failed is None  # prove the watcher has not reported the death
        assert not engine.alive()
        with pytest.raises(S.EngineDied, match='stopping the staged pair'):
            engine.restart()
    finally:
        release.set()
        engine.close()


def test_deliberate_reload_preserves_waiters_synchronization(setup):
    import threading
    root, port, cfg = setup
    engine = launch(cfg, port)
    cv, lengths = engine.slot_cv, engine.wait_lens
    old_gen = engine.gen
    ready, woke = threading.Event(), threading.Event()
    engine.waiting = 1
    lengths.append([42])
    def waiter():
        with cv:
            ready.set()
            if cv.wait_for(lambda: engine.gen > old_gen, timeout=5):
                woke.set()
    thread = threading.Thread(target=waiter)
    thread.start()
    assert ready.wait(2)
    try:
        engine.close()
        engine.restart()
        assert engine.slot_cv is cv and engine.wait_lens is lengths
        assert engine.waiting == 1 and lengths == [[42]]
        assert woke.wait(2)
    finally:
        thread.join(timeout=6)
        engine.close()


@pytest.mark.parametrize('key,first,last', [('FNX_PF_ROWS', '4096', '2048'), ('FNX_KV8', '1', '0')])
def test_stage_page_layout_settings_must_match(setup, key, first, last):
    root, port, cfg = setup
    cfg['env'][key] = first
    cfg['stage']['env'][key] = last
    with pytest.raises(SystemExit, match=key):
        S.check_stage(cfg)
    with patch.object(S, 'popen') as spawn:
        with pytest.raises(ValueError, match=key):
            launch(cfg, port)
        spawn.assert_not_called()


def test_stage_missing_draft_flags_uses_first_process_files(setup):
    root, port, cfg = setup
    cfg['args'] += ['--mtp', 'custom-draft', '--draft-vocab', 'custom-vocab']
    cfg['stage']['args'] = ['--native', 'model.gguf']
    engine = launch(cfg, port)
    try:
        last = json.loads((root / 'stage.json').read_text())
        assert last['argv'] == ['model.gguf', 'custom-draft', 'custom-vocab']
    finally:
        engine.close()
