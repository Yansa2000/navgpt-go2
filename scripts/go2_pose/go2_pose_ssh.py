#!/usr/bin/env python3
"""Deploy a read-only C++ DDS subscriber and receive JSON Lines over SSH."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile


REMOTE_DIRECTORY = '.cache/navgpt-go2-pose'
SSH_OPTIONS = ['-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=5',
               '-o', 'ServerAliveCountMax=3']


def deploy(args):
    source = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='go2-pose-deploy-') as temporary:
        temporary = Path(temporary)
        sdk = args.sdk_source
        if sdk is None:
            sdk = temporary / 'unitree_sdk2'
            subprocess.run(['git', 'clone', '--depth', '1',
                            'https://github.com/unitreerobotics/unitree_sdk2.git', str(sdk)],
                           check=True)
        sdk = sdk.resolve()
        if not (sdk / 'lib/aarch64/libunitree_sdk2.a').is_file():
            raise ValueError(f'Missing aarch64 SDK library in {sdk}')
        archive = temporary / 'source.tar.gz'
        with tarfile.open(archive, 'w:gz') as bundle:
            for name in ('CMakeLists.txt', 'go2_pose.cpp'):
                bundle.add(source / name, arcname='source/' + name)
            for name in ('CMakeLists.txt', 'include', 'lib', 'thirdparty', 'cmake'):
                bundle.add(sdk / name, arcname='sdk/' + name)

        # Reuse authentication during this deployment. SSH prompts on the terminal.
        connection = SSH_OPTIONS + ['-o', 'ControlMaster=auto', '-o', 'ControlPersist=30',
                                    '-o', f'ControlPath={temporary}/ssh-control']
        try:
            subprocess.run(['ssh', *connection, args.host,
                            f'mkdir -p "$HOME/{REMOTE_DIRECTORY}"'], check=True)
            subprocess.run(['scp', *connection, str(archive),
                            f'{args.host}:{REMOTE_DIRECTORY}/source.tar.gz'], check=True)
            script = f'''set -eu
cd "$HOME/{REMOTE_DIRECTORY}"
test "$(uname -m)" = aarch64
command -v cmake
command -v c++
tar -xzf source.tar.gz
cmake -S source -B build -DGO2_SDK_SOURCE="$PWD/sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
./build/go2_pose --help
'''
            subprocess.run(['ssh', *connection, args.host, 'sh -s'], input=script,
                           text=True, check=True)
        finally:
            subprocess.run(['ssh', *connection, '-O', 'exit', args.host],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def receive(args):
    command = f'exec "$HOME/{REMOTE_DIRECTORY}/build/go2_pose" '
    command += shlex.quote(args.interface) + ' --watch-stdin'
    if args.peer:
        command += ' --peer ' + shlex.quote(args.peer)
    # Keep stdin open for the remote lifetime. Closing it stops the subscriber.
    process = subprocess.Popen(['ssh', '-T', *SSH_OPTIONS, args.host, command],
                               stdin=subprocess.PIPE)
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
        return 130
    finally:
        if not process.stdin.closed:
            process.stdin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='unitree@192.168.100.100')
    commands = parser.add_subparsers(dest='command', required=True)
    install = commands.add_parser('deploy', help='Upload and compile on the aarch64 host')
    install.add_argument('--sdk-source', type=Path, help='Existing Unitree SDK2 C++ checkout')
    run = commands.add_parser('run', help='Receive official SportModeState as JSON Lines')
    run.add_argument('--interface', default='br0', help='DDS interface on the remote host')
    run.add_argument('--peer', help='Optional IPv4 discovery peer on the internal network')
    args = parser.parse_args()
    if args.host.startswith('-') or ':' in args.host:
        parser.error('--host must be an SSH host name or user@host')
    try:
        if args.command == 'deploy':
            deploy(args)
            return 0
        return receive(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'go2_pose_ssh: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
