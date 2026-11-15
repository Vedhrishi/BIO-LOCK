# PyInstaller spec for BioLock. Used by build.py:  BIOLOCK_BUILD=onefile|onedir  pyinstaller BioLock.spec
#
# Size is trimmed by leaving out what the app never uses:
#   * OpenCV's video-file codec library (cameras go through DirectShow / Media Foundation, not FFmpeg)
#   * the 15 Haar cascades other than the two the engine loads (face, eye)
#   * Pillow's AVIF and WebP support (the window only converts camera frames for Tk)
# The two ONNX models of the embedding matcher (biolock/models) are added as data files.
import os
import re

from PyInstaller.utils.hooks import collect_data_files

ONEFILE = os.environ.get('BIOLOCK_BUILD', 'onefile') == 'onefile'
NAME = 'BioLock' if ONEFILE else 'BioLockFast'
KEEP_CASCADES = ('haarcascade_frontalface_default.xml', 'haarcascade_eye.xml')
DROP_BINARIES = re.compile(r'opencv_videoio_ffmpeg|PIL[\\/]_avif|PIL[\\/]_webp', re.I)
EXCLUDES = ['matplotlib', 'scipy', 'pandas', 'IPython', 'pytest', 'sklearn', 'psutil.tests',
            'PIL.AvifImagePlugin', 'PIL.WebPImagePlugin', 'tkinter.test', 'numpy.tests', 'numpy.f2py']

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=collect_data_files('cv2') + [(os.path.join('biolock', 'models', '*.onnx'), os.path.join('biolock', 'models'))],
    hiddenimports=['cv2.face'],
    hookspath=[],
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)


def keep_data(item):
    name = item[0].replace('\\', '/')
    base = name.rsplit('/', 1)[-1]
    return not (name.startswith('cv2/data/haarcascade') and base not in KEEP_CASCADES)


a.datas = [d for d in a.datas if keep_data(d)]
a.binaries = [b for b in a.binaries if not DROP_BINARIES.search(b[0])]
pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name=NAME, debug=False, strip=False, upx=False,
              runtime_tmpdir=None, console=False)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME, debug=False, strip=False, upx=False,
              console=False)
    coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=NAME)
