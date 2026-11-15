"""Application logic without a GUI: what is on the drive, and what a finished attempt does to it.

The UI (biolock/ui.py) only asks this object questions and forwards button presses, so the
complete enrol -> lock -> verify -> lock-out -> wipe behaviour can be tested without a
window or a camera.
"""

import os
import time
import datetime
import threading

from . import antispoof
from . import __version__
from . import vault
from . import cryptvault
from . import winutil
from . import session as S
from .config import load_config, app_dir
from .deep import make_engine
from .metrics import MetricsLogger
from .storage import Store, DEF_STATE

# what `condition()` can return
NEW = 'new'                 # nothing enrolled on this drive
LOCKED = 'locked'           # enrolled, vault hidden
UNLOCKED = 'unlocked'       # enrolled, vault visible for this session
LEGACY = 'legacy'           # enrolment made by a release before 10.0 (cannot be verified)
DAMAGED = 'damaged'         # template or key file missing / unreadable
ORPHAN = 'orphan'           # a SecureVault with files but no enrolment

MAX_COOLDOWN_S = 300


class Refused(Exception):
    """An attempt cannot start right now; the message says why."""


class Controller:

    def __init__(self, base=None, cfg=None, clock=time.time):
        self.cfg = cfg if cfg is not None else load_config()
        self.store = Store(base if base is not None else app_dir())
        self.engine = make_engine(self.cfg, self.store.model_file)
        self.state = self.store.load_state()
        self.local = self.store.load_local()
        self.metrics = MetricsLogger(os.path.join(self.store.logs_dir, 'attempts.csv'))
        self.unlocked = False
        self.keys = cryptvault.KeyStore(self.store.lock_dir, self.store.drive_id(create=False) or '')
        self.needs_code = False             # the face matched, but this PC has no key slot yet
        self._spoof = None                  # the passive anti-spoofing network, loaded at the first attempt
        self._upgrade = None                # the new engine while a version 10 enrolment is being replaced
        # Testing-mode tags: copied into the experiment log, never used for a decision
        self.testing = False
        self.trial_label = 'genuine'
        self.lighting = ''
        self.movement = ''
        self.no_lockout = False
        self.camera_desc = ''
        self._clock = clock
        self._lock = threading.RLock()
        self._last_activity = clock()
        winutil.set_hidden(self.store.lock_dir, True)     # no-op unless the folder exists and is visible
        if self.condition() == LOCKED:
            self._seal()                        # e.g. the drive was pulled out while the vault was open

    # ---- what is on the drive -------------------------------------------------------
    def vault_has_files(self):
        for folder in (self.store.vault_dir, self.store.locked_dir):
            try:
                with os.scandir(folder) as it:
                    if any(True for _ in it):
                        return True
            except OSError:
                pass
        return False

    def condition(self):
        with self._lock:
            if self.unlocked:
                return UNLOCKED
            has_key = os.path.isfile(self.store.vault_key)
            if self.engine.trained and has_key:
                return LOCKED
            if self.store.has_legacy_model():
                return LEGACY
            if self.store.has_model() or has_key:
                return DAMAGED
            if self.vault_has_files():
                return ORPHAN
            return NEW

    @property
    def upgrade_pending(self):
        """The drive was enrolled by version 10 (LBPH template, unencrypted vault). After an unlock
        with the old matcher the owner is asked to enrol again; that also encrypts the vault."""
        return getattr(self.engine, 'upgrade_to', None) is not None and self.engine.trained

    @property
    def attempts(self):
        return int(self.state.get('attempts', 0) or 0)

    @property
    def attempts_left(self):
        return max(0, self.cfg['max_attempts'] - self.attempts)

    def cooldown_left(self):
        """Seconds until another attempt may start (after repeated liveness time-outs)."""
        try:
            return max(0.0, float(self.state.get('cooldown_until') or 0) - self._clock())
        except (TypeError, ValueError):
            return 0.0

    # ---- attempts -------------------------------------------------------------------
    def begin(self, mode, clock=time.monotonic):
        """A Session for a new attempt, or Refused."""
        with self._lock:
            cond = self.condition()
            self._upgrade = None
            engine = self.engine
            if mode == S.MODE_ENROL:
                if cond == UNLOCKED and self.upgrade_pending:
                    # re-enrolment of a version 10 drive: the new template is built by the new matcher
                    engine = self._upgrade = make_engine(dict(self.cfg, matcher=self.engine.upgrade_to))
                elif cond != NEW:
                    raise Refused('A face is already enrolled on this drive. Wipe & reset first.')
            elif cond != LOCKED:
                raise Refused('There is no enrolment to verify against.')
            left = self.cooldown_left()
            if left > 0:
                raise Refused(f'Too many incomplete liveness checks. Try again in {int(left) + 1} s.')
            if not self.store.writable():
                raise Refused(f'Drive {self.store.letter}: is read-only or full. BioLock needs to write to it.')
            self.metrics.start_attempt()
            self.touch()
            return S.Session(engine, self.cfg, mode, clock=clock,
                             spoof=self._spoof_detector() if mode == S.MODE_VERIFY else None)

    def _spoof_detector(self):
        if self.cfg['antispoof'] == 'off' or not antispoof.available():
            return None
        if self._spoof is None:
            try:
                self._spoof = antispoof.SpoofDetector()
            except Exception as e:             # an unreadable model file must not block the drive
                self.store.log('ANTISPOOF_UNAVAILABLE', f'{type(e).__name__}: {e}', 'WARN')
                return None
        return self._spoof

    def finalize(self, result):
        """Apply a finished session: train and save, or check the vault key; update the counters and
        write the logs. Called on the camera worker thread, so key derivation never blocks the window."""
        with self._lock:
            engine = self._upgrade if (result.mode == S.MODE_ENROL and self._upgrade is not None) else self.engine
            if result.mode == S.MODE_ENROL:
                self._finish_enrol(result)
            else:
                self._finish_verify(result)
            result.extra.setdefault('attempts_left', self.attempts_left)
            result.extra.setdefault('cooldown_s', self.cooldown_left())
            label = 'enrolment' if result.mode == S.MODE_ENROL else (self.trial_label if self.testing else '')
            self.metrics.log_result(result, self.cfg, trial_label=label,
                                    lighting=self.lighting if self.testing else '',
                                    movement=self.movement if self.testing else '',
                                    camera=self.camera_desc, counted=result.extra.get('counted'),
                                    note=result.extra.get('note', ''), version=__version__,
                                    matcher=engine.kind, threshold=engine.threshold)
            self.touch()
        return result

    def _finish_enrol(self, r):
        st = self.store
        if self._upgrade is not None:
            return self._finish_upgrade(r)
        if r.outcome != S.OUT_ENROLLED:
            st.log('ENROL_ABANDONED', f'{r.outcome} at {r.failed_stage or "-"}', 'WARN')
            return
        try:
            kept = self.engine.train(r.samples)                 # writes the template
            material = vault.key_material(self.engine.digest(), st.drive_id(create=True), st.volume_serial())
            vault.save_key(st.vault_key, material)
            self.keys = cryptvault.KeyStore(st.lock_dir, st.drive_id(create=False) or '')
            code, _priv = self.keys.create(trust_this_pc=True)
            r.extra['recovery_code'] = code     # shown once by the UI, never stored
            self.state = dict(DEF_STATE, enrolled=True, enrol_quality=r.quality, enrol_samples=kept,
                              enrolled_at=datetime.datetime.now().isoformat(timespec='seconds'),
                              total_unlocks=self.state.get('total_unlocks', 0))
            st.save_state(self.state)
            st.vault_hide()
            r.extra['samples_kept'] = kept
            r.message = f'Enrolment complete ({kept} samples kept).'
            st.log('ENROLLED', f'drive={st.letter}:  samples={kept}')
        except Exception as e:                                   # full / unplugged / read-only drive
            self.engine.forget()
            for p in (st.model_file, st.vault_key, self.keys.pub_file, self.keys.slot_file):
                try:
                    os.remove(p)
                except OSError:
                    pass
            r.outcome = S.OUT_ERROR
            r.message = f'The enrolment could not be saved: {e}'
            st.log('ENROL_FAILED', f'{type(e).__name__}: {e}', 'WARN')
        finally:
            r.samples = []                                       # face crops are never kept in memory

    def _finish_upgrade(self, r):
        """Replace a version 10 enrolment with one made by the new matcher, create the vault keys and
        encrypt the vault. The old template and key file are restored if anything fails, so the drive
        never ends up without a usable enrolment, and the vault files are never touched."""
        st, new = self.store, self._upgrade
        self._upgrade = None
        try:
            if r.outcome != S.OUT_ENROLLED:
                st.log('UPGRADE_ABANDONED', f'{r.outcome} at {r.failed_stage or "-"}', 'WARN')
                return
            backup = {}
            for p in (st.model_file, st.vault_key):
                with open(p, 'rb') as f:
                    backup[p] = f.read()
            try:
                new.model_path = st.model_file
                kept = new.train(r.samples, save=False)
                new.save()
                material = vault.key_material(new.digest(), st.drive_id(create=True), st.volume_serial())
                vault.save_key(st.vault_key, material)
                keys = cryptvault.KeyStore(st.lock_dir, st.drive_id(create=False) or '')
                code, _priv = keys.create(trust_this_pc=True)
            except Exception as e:
                for p, data in backup.items():
                    try:
                        winutil.atomic_write(p, data)
                    except OSError:
                        pass
                for p in (os.path.join(st.lock_dir, 'vault.pub'), os.path.join(st.lock_dir, 'vault.slots')):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                r.outcome = S.OUT_ERROR
                r.message = f'The new enrolment could not be saved; the previous one is still in use: {e}'
                st.log('UPGRADE_FAILED', f'{type(e).__name__}: {e}', 'WARN')
                return
            self.engine, self.keys = new, keys
            r.extra.update(recovery_code=code, samples_kept=kept, upgraded=True)
            self.state.update(enrolled=True, enrol_quality=r.quality, enrol_samples=kept, attempts=0,
                              enrolled_at=datetime.datetime.now().isoformat(timespec='seconds'),
                              matcher=new.kind)
            st.save_state(self.state)
            if not self.unlocked:                   # locked (e.g. idle) while the samples were captured
                self._seal()
            r.message = f'Enrolment renewed ({kept} samples kept); the vault is now encrypted when locked.'
            st.log('UPGRADED', f'drive={st.letter}:  matcher={new.kind}  samples={kept}')
        finally:
            r.samples = []

    def _finish_verify(self, r):
        st, c = self.store, self.cfg
        if r.outcome == S.OUT_ACCEPT:
            material = vault.key_material(self.engine.digest(), st.drive_id(create=False), st.volume_serial())
            if vault.verify_key(st.vault_key, material):
                priv = self.keys.open_here() if self.keys.exists() else None
                if not self.keys.exists():       # enrolment without vault keys: nothing to decrypt
                    st.vault_show()
                    self.unlocked = True
                elif priv is not None:
                    self._open(priv)
                else:
                    self.needs_code = True      # the UI asks for the recovery code, then calls unlock_with_code
                    r.extra['needs_code'] = True
                self.state.update(attempts=0, live_fails=0, cooldown_until=0,
                                  total_unlocks=int(self.state.get('total_unlocks', 0) or 0) + 1,
                                  last_unlock=datetime.datetime.now().isoformat(timespec='seconds'))
                st.save_state(self.state)
                st.log('UNLOCKED' if self.unlocked else 'FACE_OK_CODE_NEEDED', f'drive={st.letter}:  score={r.score:.0f}')
            else:
                r.outcome, r.failed_stage = S.OUT_REJECT, 'key'
                r.message = ('The face matched, but the enrolment on this drive does not belong to its key '
                             '(files were changed, or copied from another drive).')
                r.extra['counted'] = False
                st.log('KEY_MISMATCH', f'drive={st.letter}:', 'WARN')
        elif r.outcome == S.OUT_REJECT and r.failed_stage == 'match':
            counted = not (self.testing and self.no_lockout)
            r.extra['counted'] = counted
            if counted:
                self.state['attempts'] = self.attempts + 1
                st.save_state(self.state)
            shown = '-' if r.score is None else f'{r.score:.0f}'
            st.log('FAILED', f'score={shown}  attempts={self.attempts}/{c["max_attempts"]}'
                   + ('' if counted else '  (testing, not counted)'), 'WARN')
            if counted and self.attempts >= c['max_attempts']:
                self.wipe(reason=f'{c["max_attempts"]} failed face matches')
                r.extra['wiped'] = True
        elif r.outcome == S.OUT_TIMEOUT or (r.outcome == S.OUT_REJECT and r.failed_stage == 'spoof'):
            # neither is a failed face match: no attempt is used up, repeated ones cause a waiting time
            r.extra['counted'] = False
            fails = int(self.state.get('live_fails', 0) or 0) + 1
            self.state['live_fails'] = fails
            if fails >= c['liveness_fail_limit'] and not (self.testing and self.no_lockout):
                wait = min(MAX_COOLDOWN_S, c['liveness_cooldown_s'] * 2 ** (fails - c['liveness_fail_limit']))
                self.state['cooldown_until'] = self._clock() + wait
            st.save_state(self.state)
            if r.failed_stage == 'spoof':
                st.log('REPRODUCTION_SUSPECTED', f'spoof_probability={r.spoof_score:.3f}  in_a_row={fails}', 'WARN')
            else:
                st.log('LIVENESS_TIMEOUT', f'stage={r.failed_stage}  in_a_row={fails}', 'WARN')
        else:
            r.extra['counted'] = False

    # ---- vault ------------------------------------------------------------------------
    def touch(self):
        self._last_activity = self._clock()

    def idle_seconds(self):
        return self._clock() - self._last_activity

    def auto_lock_in(self):
        """Seconds until the open vault locks itself; None while it is not open."""
        if not self.unlocked:
            return None
        return self.cfg['auto_lock_mins'] * 60.0 - self.idle_seconds()

    def open_vault(self):
        """Make sure the vault folder exists and is visible; returns its path (only while unlocked)."""
        with self._lock:
            if not self.unlocked:
                raise Refused('The vault is locked.')
            self.store.vault_show()
            self.touch()
            return self.store.vault_dir

    def _open(self, priv):
        done, failed = cryptvault.open_folder(self.store.locked_dir, self.store.vault_dir, priv)
        self.store.vault_show()
        self.unlocked, self.needs_code = True, False
        self.last_open = (done, failed)
        return done, failed

    def _seal(self):
        """Encrypt whatever is in the plaintext folder. Needs no secret."""
        if not self.keys.exists():
            self.store.vault_hide()
            return 0, 0
        done, failed = cryptvault.seal_folder(self.store.vault_dir, self.store.locked_dir, self.keys.public())
        self.store.vault_hide()
        return done, failed

    def unlock_with_code(self, code, trust_this_pc=True):
        """After a face match on a PC without a key slot: open the vault with the recovery code."""
        with self._lock:
            if not self.needs_code:
                raise Refused('Verify your face first.')
            try:
                priv = self.keys.open_with_code(code)
            except cryptvault.VaultError as e:
                self.store.log('RECOVERY_CODE_WRONG', f'drive={self.store.letter}:', 'WARN')
                raise Refused(str(e))
            if trust_this_pc:
                self.keys.trust_this_pc(priv)
            self._open(priv)
            self.store.log('UNLOCKED', f'drive={self.store.letter}:  with recovery code')
            self.touch()

    def lock(self, reason=''):
        with self._lock:
            self.needs_code = False
            if self.unlocked:
                done, failed = self._seal()
                self.last_seal = (done, failed)
                self.unlocked = False
                self.store.log('LOCKED', f'drive={self.store.letter}:' + (f'  ({reason})' if reason else ''))

    def wipe(self, reason='requested'):
        """Application-level reset: enrolment, key, state, audit log and the contents of SecureVault."""
        with self._lock:
            self.engine.forget()
            self.store.wipe(include_vault=True)
            self.unlocked = self.needs_code = False
            self.state = dict(DEF_STATE)
            self.local = self.store.load_local()
            try:
                self.store.save_state(self.state)
                self.store.log('WIPE', f'drive={self.store.letter}:  reason={reason}', 'WARN')
            except Exception:
                pass

    # ---- settings -------------------------------------------------------------------------
    def set_camera(self, index, backend=None, desc=''):
        with self._lock:
            self.local['cam_index'] = index
            self.local['cam_backend'] = backend
            self.camera_desc = desc
            try:
                self.store.save_local(self.local)
            except Exception:
                pass

    def trial_counts(self):
        return self.metrics.trial_counts()
