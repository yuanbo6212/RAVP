"""Select a registered trajectory branch from delivered RGB-D observations."""
from dataclasses import dataclass

import numpy as np


NS = 1_000_000_000


@dataclass(frozen=True)
class SupportConfig:
    window_ns: int = 1_500_000_000
    sample_separation_ns: int = 200_000_000
    target_sigma_m: float = .23
    blocker_sigma_m: float = .34
    missed_visible_likelihood: float = .30
    required_row_mass: float = .90
    minimum_frames: int = 2


@dataclass(frozen=True)
class CameraEvidence:
    capture_ns: int
    available_ns: int
    target_xyz: np.ndarray | None
    blocker_xyz: np.ndarray | None
    predicted_target_visibility: np.ndarray | None = None
    predicted_blocker_visibility: np.ndarray | None = None


class ModeSupport:
    """Finite-hypothesis likelihood on measured surfaces at capture time."""

    def __init__(self, position_models, prior, target_half, blocker_half, config=SupportConfig()):
        self.position_models = position_models
        prior = np.asarray(prior, dtype=float)
        if prior.shape != (6,) or np.any(prior <= 0.) or not np.isfinite(prior).all():
            raise ValueError('Six finite positive hypothesis weights are required')
        self.prior = prior/prior.sum()
        self.target_half = np.asarray(target_half, dtype=float)[:2]
        self.blocker_half = np.asarray(blocker_half, dtype=float)[:2]
        if (self.target_half.shape != (2,) or self.blocker_half.shape != (2,) or
                np.any(self.target_half < 0.) or np.any(self.blocker_half < 0.)):
            raise ValueError('Both marker footprints need two nonnegative half sizes')
        self.config = config
        self.frames = []

    def observe(self, evidence):
        if evidence.capture_ns < 0 or evidence.available_ns < evidence.capture_ns:
            raise ValueError('Capture time must precede delivery')
        if self.frames and (evidence.capture_ns <= self.frames[-1].capture_ns or
                            evidence.available_ns < self.frames[-1].available_ns):
            raise ValueError('Camera evidence must be stored once in timestamp order')
        self.frames.append(evidence)

    @staticmethod
    def surface_log_likelihood(measured, centres, half, sigma):
        measured = np.asarray(measured, dtype=float)
        if measured.shape != (3,) or not np.isfinite(measured).all():
            raise ValueError('A visible actor must have a finite ENU position')
        outside = np.maximum(np.abs(centres[..., :2]-measured[:2])-half, 0.)
        squared = np.sum(outside**2, axis=1)
        return -np.minimum(squared/(2*sigma*sigma), 12.)

    def estimate(self, now_ns, assignment, *, earliest_issue_ns=0, use_absence=True):
        assignment = np.asarray(assignment, dtype=int)
        if assignment.shape != (6,) or np.any(assignment < 0):
            raise ValueError('All six modes need a row in the candidate bank')
        c = self.config
        evidence = [f for f in self.frames if f.available_ns <= now_ns and f.capture_ns >= now_ns-c.window_ns]
        keep, last = [], now_ns+c.sample_separation_ns
        for frame in reversed(evidence):
            if last-frame.capture_ns >= c.sample_separation_ns:
                keep.append(frame)
                last = frame.capture_ns
        keep.reverse()
        logs = np.log(self.prior)
        informative = []
        frame_receipts = []
        if keep:
            target, blocker = self.position_models(np.asarray([f.capture_ns/NS for f in keep]))
            for f, targets, blockers in zip(keep, target, blocker, strict=True):
                feature = np.zeros(6)
                for measured, centres, half, sigma, visibility in (
                    (f.target_xyz, targets, self.target_half, c.target_sigma_m, f.predicted_target_visibility),
                    (f.blocker_xyz, blockers, self.blocker_half, c.blocker_sigma_m, f.predicted_blocker_visibility),
                ):
                    if measured is not None:
                        feature += self.surface_log_likelihood(measured, centres, half, sigma)
                    elif visibility is not None and use_absence:
                        visibility = np.asarray(visibility, dtype=bool)
                        if visibility.shape != (6,):
                            raise ValueError('Per-mode visibility must have six entries')
                        feature += np.where(visibility, np.log(c.missed_visible_likelihood), 0.)
                logs += feature
                if np.ptp(feature) > 1.e-8:
                    informative.append(f.capture_ns)
                frame_receipts.append(dict(capture_ns=f.capture_ns, available_ns=f.available_ns,
                                           target=f.target_xyz is not None, blocker=f.blocker_xyz is not None,
                                           log_likelihood=feature.tolist()))
        posterior = np.exp(logs-np.max(logs))
        posterior /= posterior.sum()
        row_mass = {int(row):float(posterior[assignment==row].sum()) for row in np.unique(assignment)}
        highest = min(row_mass, key=lambda row: (-row_mass[row], row))
        selected = (highest if now_ns >= earliest_issue_ns and row_mass[highest] >= c.required_row_mass
                    and len(informative) >= c.minimum_frames else None)
        return dict(now_ns=now_ns, earliest_issue_ns=earliest_issue_ns, selected_row=selected,
                    proposed_row=highest, row_mass=row_mass, posterior=posterior.tolist(),
                    informative_capture_ns=informative, camera_sources=frame_receipts)
