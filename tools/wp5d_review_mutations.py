"""Reject concrete broken production variants in private copies; remote CPU runner only."""
from pathlib import Path
import shutil
import subprocess

root = Path('out/review/mutations')
root.mkdir(parents=True, exist_ok=False)
server = Path('tools/sfnx.cpp').read_text()
mutations = {
    'best-slot': ('int best_slot(', '        drain_pipe();', ''),
    'parking': ('bool make_room(', '        drain_pipe();', ''),
    'arena': ('void upkeep(', '        drain_pipe();', ''),
    'prompt': ('std::function<void(int, int)> progress(', '                drain_pipe();', ''),
    'quit': ('void run() {', 'if (cmd == "QUIT") { drain_pipe(); return; }', 'if (cmd == "QUIT") { return; }'),
    'cancel': ('void decode_step()', 'if (stopped) drain_pipe();', 'if (stopped) {}'),
    'shortage-peer': ('void decode_step()', 'if (!ready || !pipe_done.empty()) drain_pipe();', 'if (!ready || !pipe_done.empty()) {}'),
}


def reject(binary, log):
    with log.open('w') as stream:
        run = subprocess.run(['timeout', '20', str(binary)], stdout=stream, stderr=subprocess.STDOUT, check=False)
    if run.returncode != 1:
        raise SystemExit(f'FAIL: broken production variant not promptly rejected: {binary} rc={run.returncode}')
    evidence = log.read_text()
    expected = ('pending window at state access', 'Server left FIFO') if binary.parent.name in mutations else (('actual SeqState total',) if binary.parent.name == 'remote-total-zero' else ('waiting for',))
    if not any(message in evidence for message in expected):
        raise SystemExit(f'FAIL: variant failed without the expected regression evidence: {binary}')
    print('REJECTED', binary, 'exit', run.returncode, flush=True)


for label, (start, old, replacement) in mutations.items():
    directory = root / label
    (directory / 'tools').mkdir(parents=True)
    (directory / 'src').mkdir()
    for file in ('sfnx_server_test.cpp', 'sfnx_server_fake.hpp', 'sfnx_input.hpp', 'serve_sched.hpp'):
        shutil.copy2(Path('tools') / file, directory / 'tools' / file)
    shutil.copy2('src/env.hpp', directory / 'src/env.hpp')
    offset = server.index(start)
    before, after = server[:offset], server[offset:]
    assert old in after
    (directory / 'tools/sfnx.cpp').write_text(before + after.replace(old, replacement, 1))
    binary = directory / 'broken'
    subprocess.run(['g++-14', '-O2', '-std=c++17', '-pthread', '-o', str(binary), str(directory / 'tools/sfnx_server_test.cpp')], check=True)
    reject(binary, directory / 'result.log')

for label in ('remote-total-zero', 'missing-saved-reply'):
    directory = root / label
    (directory / 'tools').mkdir(parents=True)
    (directory / 'src').mkdir()
    for file in Path('src').iterdir():
        if file.is_file() and file.suffix in ('.hpp', '.cuh'):
            shutil.copy2(file, directory / 'src' / file.name)
    shutil.copy2('src/seq_state.cpp', directory / 'src/seq_state.cpp')
    shutil.copy2('tools/pipe_state_test.cpp', directory / 'tools/pipe_state_test.cpp')
    if label == 'remote-total-zero':
        path = directory / 'src/seq_state.cpp'
        path.write_text(path.read_text().replace('size_t t = remote_bytes;', 'size_t t = 0;'))
    else:
        path = directory / 'src/pipe_state.hpp'
        path.write_text(path.read_text().replace('remote.chan.reply(PK_SAVED, number, saved);', '(void) number;'))
    binary = directory / 'broken'
    # Same CPU recipe/shape defines as Makefile's pipe_state_test; no CUDA context or GPU execution.
    command = ['g++-14', '-O2', '-std=c++17', '-pthread', '-I/usr/local/cuda/include',
               '-DFNX_NCARD=4', '-DFNX_27B=0', '-DFNX_35B=0', '-DFNX_NANO=0', '-DFNX_DS41=0',
               '-o', str(binary), str(directory / 'tools/pipe_state_test.cpp'), str(directory / 'src/seq_state.cpp')]
    subprocess.run(command, check=True)
    reject(binary, directory / 'result.log')
