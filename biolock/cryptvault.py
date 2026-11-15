"""Encryption of the vault's files (since 11.0 the vault is encrypted at rest, not just hidden).

Layout on the drive:

    .biolock/vault.pub        X25519 public key of the vault
    .biolock/vault.slots      the private key, wrapped once per "slot":
                                recovery   scrypt(recovery code) -> AES-256-GCM
                                dpapi      Windows DPAPI of one user account on one PC
    SecureVault.locked/       one sealed file per vault file: random name, content and
                              original path encrypted (ChaCha20-Poly1305, 1 MiB chunks)
    SecureVault/              plaintext working folder, exists only while unlocked

Sealing needs only the public key, so the app can lock files without any secret: at
"Lock", at auto-lock, and at start-up if the drive was pulled out while open. Opening
needs the private key, which comes from a slot.

What protects what:
  * A lost or stolen drive: the files can only be read with the recovery code. The
    DPAPI slot is useless on any other PC or Windows account.
  * Someone else at your own PC, in your Windows account: the face check is the gate.
    That is a convenience gate, not a cryptographic one: software running as you could
    ask DPAPI for the key without the app.
  * While unlocked the files are in plaintext in SecureVault/. Deleting them at lock
    is best effort on flash storage (no guaranteed overwrite).
"""

import os
import json
import base64
import ctypes
import secrets
import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from . import winutil

MAGIC = b'BLK1'
CHUNK = 1 << 20
SCRYPT_N, SCRYPT_R, SCRYPT_P = 1 << 15, 8, 1
CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'      # no 0/O, 1/I


class VaultError(Exception):
    pass


# ---- recovery code ------------------------------------------------------------
def new_recovery_code(groups=5, size=5):
    """25 random characters (125 bits), shown once at enrolment: XXXXX-XXXXX-XXXXX-XXXXX-XXXXX."""
    return '-'.join(''.join(secrets.choice(CODE_ALPHABET) for _ in range(size)) for _ in range(groups))


def _normalise(code):
    return ''.join(ch for ch in str(code).upper() if ch.isalnum()).encode('ascii', 'ignore')


# ---- key slots -------------------------------------------------------------------
def _raw_private(priv):
    return priv.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                              serialization.NoEncryption())


def _raw_public(pub):
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _b64(b):
    return base64.b64encode(b).decode('ascii')


def _scrypt(code, salt):
    return Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P).derive(_normalise(code))


def _recovery_slot(raw_priv, code):
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    blob = AESGCM(_scrypt(code, salt)).encrypt(nonce, raw_priv, b'biolock-recovery')
    return {'type': 'recovery', 'salt': _b64(salt), 'nonce': _b64(nonce), 'blob': _b64(blob)}


class _Blob(ctypes.Structure):
    _fields_ = [('cbData', ctypes.c_uint32), ('pbData', ctypes.POINTER(ctypes.c_char))]


def _dpapi(data, entropy, protect):
    if not winutil.IS_WIN:
        raise VaultError('DPAPI is only available on Windows')
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    src = _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char)))
    ent = _Blob(len(entropy), ctypes.cast(ctypes.create_string_buffer(entropy, len(entropy)),
                                          ctypes.POINTER(ctypes.c_char)))
    out = _Blob()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if not fn(ctypes.byref(src), None, ctypes.byref(ent), None, None, 0x1, ctypes.byref(out)):   # no UI
        raise VaultError('Windows could not %s the key' % ('protect' if protect else 'release'))
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def _host():
    return f"{os.environ.get('COMPUTERNAME', '?')}\\{os.environ.get('USERNAME', '?')}"


class KeyStore:
    """The vault's key pair and its slots (files in the drive's .biolock folder)."""

    def __init__(self, lock_dir, drive_id=''):
        self.pub_file = os.path.join(lock_dir, 'vault.pub')
        self.slot_file = os.path.join(lock_dir, 'vault.slots')
        self.entropy = b'BioLock-vault|' + str(drive_id).encode('utf-8')

    def exists(self):
        return os.path.isfile(self.pub_file) and os.path.isfile(self.slot_file)

    def public(self):
        with open(self.pub_file, 'rb') as f:
            raw = f.read()
        if len(raw) != 32:
            raise VaultError('The vault public key is damaged.')
        return X25519PublicKey.from_public_bytes(raw)

    def _slots(self):
        try:
            with open(self.slot_file, 'r', encoding='utf-8') as f:
                slots = json.load(f)
            return slots if isinstance(slots, list) else []
        except (OSError, ValueError):
            return []

    def _save(self, slots):
        winutil.atomic_write(self.slot_file, json.dumps(slots).encode('utf-8'))

    def create(self, trust_this_pc=True):
        """New key pair. Returns (recovery code, private key). The code is not stored anywhere."""
        priv = X25519PrivateKey.generate()
        code = new_recovery_code()
        winutil.atomic_write(self.pub_file, _raw_public(priv.public_key()))
        self._save([_recovery_slot(_raw_private(priv), code)])
        if trust_this_pc:
            self.trust_this_pc(priv)
        return code, priv

    def trust_this_pc(self, priv):
        """Add a slot that this Windows account on this PC can open without the recovery code."""
        try:
            blob = _dpapi(_raw_private(priv), self.entropy, True)
        except (VaultError, OSError, AttributeError):
            return False
        slots = [s for s in self._slots() if not (s.get('type') == 'dpapi' and s.get('host') == _host())]
        slots.append({'type': 'dpapi', 'host': _host(), 'blob': _b64(blob)})
        self._save(slots)
        return True

    def trusted_here(self):
        return any(s.get('type') == 'dpapi' and s.get('host') == _host() for s in self._slots())

    def _check(self, raw):
        priv = X25519PrivateKey.from_private_bytes(raw)
        if _raw_public(priv.public_key()) != _raw_public(self.public()):
            raise VaultError('The key does not belong to this vault.')
        return priv

    def open_here(self):
        """Private key from this PC's DPAPI slot, or None."""
        for s in self._slots():
            if s.get('type') == 'dpapi' and s.get('host') == _host():
                try:
                    return self._check(_dpapi(base64.b64decode(s['blob']), self.entropy, False))
                except Exception:
                    continue
        return None

    def open_with_code(self, code):
        """Private key from the recovery code; raises VaultError when the code is wrong."""
        for s in self._slots():
            if s.get('type') != 'recovery':
                continue
            try:
                key = _scrypt(code, base64.b64decode(s['salt']))
                raw = AESGCM(key).decrypt(base64.b64decode(s['nonce']), base64.b64decode(s['blob']), b'biolock-recovery')
                return self._check(raw)
            except (InvalidTag, ValueError, KeyError):
                continue
        raise VaultError('That recovery code does not open this vault.')


# ---- sealed files ----------------------------------------------------------------------
def _file_key(shared, eph_pub, vault_pub):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'BioLock-file|' + eph_pub + vault_pub).derive(shared)


def _nonce(i):
    return struct.pack('>IQ', 0, i)


def seal_file(src, dst, rel_path, pub):
    """Encrypt one file for the vault's public key. The original path travels inside the ciphertext."""
    eph = X25519PrivateKey.generate()
    eph_pub, vault_pub = _raw_public(eph.public_key()), _raw_public(pub)
    aead = ChaCha20Poly1305(_file_key(eph.exchange(pub), eph_pub, vault_pub))
    st = os.stat(src)
    head = json.dumps({'path': rel_path.replace('\\', '/'), 'size': st.st_size, 'mtime': st.st_mtime}).encode('utf-8')
    tmp = dst + '.part'
    with open(src, 'rb') as fin, open(tmp, 'wb') as out:
        out.write(MAGIC + eph_pub)
        ct = aead.encrypt(_nonce(0), head, b'head')
        out.write(struct.pack('>I', len(ct)) + ct)
        i, block = 1, fin.read(CHUNK)
        while True:
            nxt = fin.read(CHUNK)
            ct = aead.encrypt(_nonce(i), block, b'last' if not nxt else b'more')
            out.write(struct.pack('>I', len(ct)) + ct)
            if not nxt:
                break
            i, block = i + 1, nxt
        out.flush()
        try:
            os.fsync(out.fileno())
        except OSError:
            pass
    os.replace(tmp, dst)


def open_file(src, vault_dir, priv):
    """Decrypt one sealed file into vault_dir. Returns the path written. Raises VaultError if it does not verify."""
    vault_pub = _raw_public(priv.public_key())
    root = os.path.abspath(vault_dir)
    tmp = None
    try:
        with open(src, 'rb') as f:
            if f.read(4) != MAGIC:
                raise VaultError('not a sealed vault file')
            eph_pub = f.read(32)
            aead = ChaCha20Poly1305(_file_key(priv.exchange(X25519PublicKey.from_public_bytes(eph_pub)), eph_pub, vault_pub))

            def chunk():
                raw = f.read(4)
                if len(raw) != 4:
                    raise VaultError('sealed file is cut short')
                n = struct.unpack('>I', raw)[0]
                if n > CHUNK + 64:
                    raise VaultError('sealed file is damaged')
                return f.read(n)
            head = json.loads(aead.decrypt(_nonce(0), chunk(), b'head'))
            dst = os.path.abspath(os.path.join(root, *str(head['path']).split('/')))
            if os.path.commonpath([root, dst]) != root or dst == root:
                raise VaultError('sealed file names a path outside the vault')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + '.part'
            with open(tmp, 'wb') as out:
                i = 1
                while True:
                    ct = chunk()
                    try:
                        out.write(aead.decrypt(_nonce(i), ct, b'more'))
                    except InvalidTag:
                        out.write(aead.decrypt(_nonce(i), ct, b'last'))
                        break
                    i += 1
            if f.read(1):
                raise VaultError('sealed file has data after its end')
        if os.path.exists(dst) and os.path.getmtime(dst) > float(head.get('mtime', 0)) + 1e-3:
            os.remove(tmp)                  # a newer version of this file is already there: keep it
            return dst
        os.replace(tmp, dst)
        try:
            os.utime(dst, (head['mtime'], head['mtime']))
        except (OSError, KeyError, TypeError):
            pass
        return dst
    except (InvalidTag, ValueError, KeyError, OSError) as e:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
        raise VaultError(f'{os.path.basename(src)} could not be opened: {type(e).__name__}') from None


HELD = '.sealing'         # a file being sealed; never deleted or sealed automatically


def _take(path):
    """Rename a plaintext file so that nothing else can use it while it is sealed and erased. Fails (OSError)
    when another program has it open, which is exactly when it must not be sealed: its plaintext could still
    change, and a sealed copy next to a newer plaintext would be stale."""
    held = path + '.' + secrets.token_hex(4) + HELD
    os.replace(path, held)
    return held


def _erase(path):
    """Overwrite once, then delete. On flash media old blocks may survive; this is best effort."""
    try:
        size = os.path.getsize(path)
        with open(path, 'r+b') as f:
            left = size
            while left > 0:
                n = min(left, CHUNK)
                f.write(b'\0' * n)
                left -= n
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        pass
    os.remove(path)


def seal_folder(vault_dir, locked_dir, pub):
    """Encrypt every file below vault_dir into locked_dir and remove the plaintext.
    Returns (files sealed, files that could not be sealed or removed, e.g. still open in another program)."""
    if not os.path.isdir(vault_dir):
        return 0, 0
    os.makedirs(locked_dir, exist_ok=True)
    winutil.set_hidden(locked_dir, True)
    done = failed = 0
    for folder, _dirs, files in os.walk(vault_dir):
        for name in files:
            src = os.path.join(folder, name)
            if name.endswith('.part'):
                try:
                    os.remove(src)
                except OSError:
                    pass
                continue
            if name.endswith(HELD):         # left over from an interrupted lock: kept for the user, not touched
                failed += 1
                continue
            dst = os.path.join(locked_dir, secrets.token_hex(12) + '.blk')
            rel = os.path.relpath(src, vault_dir)
            try:
                held = _take(src)
            except OSError:
                failed += 1                 # in use elsewhere: stays readable until the next lock
                continue
            try:
                seal_file(held, dst, rel, pub)
            except OSError:
                for p in (dst + '.part', dst):
                    if os.path.exists(p):
                        os.remove(p)
                os.replace(held, src)       # nothing sealed: the plaintext goes back where it was
                failed += 1
                continue
            try:
                _erase(held)
            except OSError:
                pass                        # sealed; the leftover is harmless and is not sealed again
            done += 1
    for folder, _dirs, _files in os.walk(vault_dir, topdown=False):
        try:
            os.rmdir(folder)                # only succeeds for empty folders
        except OSError:
            pass
    return done, failed


def open_folder(locked_dir, vault_dir, priv):
    """Decrypt every sealed file into vault_dir. Returns (files opened, files that failed and stay sealed)."""
    os.makedirs(vault_dir, exist_ok=True)
    done = failed = 0
    if not os.path.isdir(locked_dir):
        return 0, 0
    for name in sorted(os.listdir(locked_dir)):
        src = os.path.join(locked_dir, name)
        if name.endswith('.part'):
            os.remove(src)
            continue
        if not name.endswith('.blk'):
            continue
        try:
            open_file(src, vault_dir, priv)
            os.remove(src)
            done += 1
        except (VaultError, OSError):
            failed += 1
    return done, failed


def sealed_count(locked_dir):
    try:
        return sum(1 for n in os.listdir(locked_dir) if n.endswith('.blk'))
    except OSError:
        return 0
