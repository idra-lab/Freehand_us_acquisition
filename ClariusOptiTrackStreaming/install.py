#!/usr/bin/env python3
"""Install the built plugin, bridge, SDK runtimes and a desktop launcher."""
import argparse
from pathlib import Path
import subprocess


def desktop_quote(value):
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('`', '\\`').replace('$', '\\$').replace('%', '%%') + '"'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=Path(__file__).resolve().parent / 'build')
    parser.add_argument('--prefix', type=Path, default=Path.home() / '.local')
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    subprocess.run(['cmake', '--install', str(args.build.resolve()), '--prefix', str(prefix)], check=True)
    plugins = prefix / 'lib' / 'ClariusOptiTrackStreaming'
    if not (plugins / 'libClariusOptiTrackStreaming.so').is_file():
        raise SystemExit('Native plugin missing; configure BUILD_PLUGIN=ON first.')
    desktop = prefix / 'share' / 'applications' / 'imfusion-clarius-optitrack.desktop'
    desktop.parent.mkdir(parents=True, exist_ok=True)
    desktop.write_text(
        '[Desktop Entry]\nType=Application\n'
        'Name=ImFusion Suite — Clarius + OptiTrack\n'
        'Comment=ImFusion with the native ultrasound and probe streaming plugin\n'
        'Exec=/usr/bin/env ' + desktop_quote('IMFUSION_PLUGIN_PATH=' + str(plugins)) + ' /usr/bin/ImFusionSuite\n'
        'Icon=applications-science\nTerminal=false\nCategories=Science;\n', encoding='utf-8')
    print(f'Installed: {plugins}\nLauncher: {desktop}')
    print('Close/reopen ImFusion using this launcher. Open Streaming → Clarius + OptiTrack Streaming.')


if __name__ == '__main__':
    main()
