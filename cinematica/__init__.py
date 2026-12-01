"""Cinemática do UFACTORY xArm7: fkine, ikine, jacobiana e manipulabilidade."""

from .fkine import fkine, frames, pose_error, rot_error_deg
from .ikine import IKError, IKResult, ikine, ikine_or_raise, ikine_solucoes
from .jacobiana import elipsoide_velocidade, jacobiana, jacobiana_numerica, manipulabilidade
from .robo import N_JUNTAS, Q_HOME, Q_MAX, Q_MIN, QD_MAX

__all__ = [
    "fkine", "frames", "pose_error", "rot_error_deg",
    "IKError", "IKResult", "ikine", "ikine_or_raise", "ikine_solucoes",
    "jacobiana", "jacobiana_numerica", "manipulabilidade", "elipsoide_velocidade",
    "N_JUNTAS", "Q_HOME", "Q_MAX", "Q_MIN", "QD_MAX",
]
