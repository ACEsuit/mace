from __future__ import annotations

from enum import Enum


class DefaultKeys(Enum):
    ENERGY = "REF_energy"
    FORCES = "REF_forces"
    STRESS = "REF_stress"
    VIRIALS = "REF_virials"
    DIPOLE = "dipole"
    POLARIZABILITY = "polarizability"
    HEAD = "head"
    CHARGES = "REF_charges"
    # the spellings ASE calculator users and OMol25-style files use
    TOTAL_CHARGE = "charge"
    TOTAL_SPIN = "spin"
    ELEC_TEMP = "elec_temp"
    EXTERNAL_FIELD = "external_field"
    MAGMOM = "REF_magmom"
    MAGFORCES = "REF_magforces"

    @staticmethod
    def keydict() -> dict[str, str]:
        key_dict = {}
        for member in DefaultKeys:
            key_name = f"{member.name.lower()}_key"
            key_dict[key_name] = member.value
        return key_dict
