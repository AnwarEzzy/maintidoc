"""Versioned, fictional maintenance documents and deterministic relevance labels."""

from dataclasses import dataclass


DATASET_VERSION = "synthetic-maintenance-fr-en-v1"
TOPICS = ("steady", "flashing", "ready", "filter", "serial")


@dataclass(frozen=True, slots=True)
class Case:
    identifier: str
    split: str
    language: str
    question: str
    observation: str
    passages: tuple[str, ...]
    relevance: tuple[int, ...]


TRAIN_QUESTIONS = {
    "fr": (
        "Sur le {code}, que signifie le voyant orange allumé en continu ?",
        "Pourquoi le voyant orange du {code} clignote-t-il ?",
        "Quel voyant du {code} indique que l'équipement est prêt ?",
        "À quelle fréquence le manuel du {code} prévoit-il la révision du filtre ?",
        "Où lire le numéro de série de l'unité {code} ?",
    ),
    "en": (
        "What does a steady amber indicator on {code} mean?",
        "What does the blinking amber lamp on {code} signal?",
        "Which indicator shows {code} is ready?",
        "How often does the {code} manual call for a filter service?",
        "Where can I find the serial number on {code}?",
    ),
}

TEST_QUESTIONS = {
    "fr": (
        "Le témoin ORANGE du {code} ne clignote pas. Quel état signale-t-il ?",
        "La lampe orange du panneau {code} s'allume par intermittence. À quoi cela correspond-il ?",
        "Comment reconnaître que le {code} est disponible pour le service ?",
        "Quel délai sépare deux révisions du filtre sur le {code} ?",
        "Sur le {code}, quel emplacement permet de relever la référence unique de la machine ?",
    ),
    "en": (
        "The amber light on {code} is continuously lit. What state is indicated?",
        "What condition is reported when the {code} amber signal alternates on and off?",
        "How do I tell from the {code} panel that the unit is available for service?",
        "What interval is specified between two {code} filter services?",
        "Where is the unique unit identifier stamped for {code}?",
    ),
}


def synthetic_cases() -> list[Case]:
    cases = []
    for index in range(20):
        split = "train" if index < 16 else "test"
        family = "pump" if index % 2 == 0 else "compressor"
        code = f"{'PT' if family == 'pump' else 'CP'}-{110 + index}"
        filter_part = ("intake mesh", "suction basket", "air cartridge", "return screen")[index % 4]
        steady_state = ("filter inspection required", "low intake flow", "pressure review pending")[index % 3]
        blink_state = ("controller warm-up", "sensor registration", "service reminder acknowledged")[index % 3]
        ready_label = ("RUN", "READY", "AVAILABLE", "SERVICE OK")[index % 4]
        interval = (125, 200, 375, 500)[index % 4]
        location = ("right side of the frame", "inside the inspection cover", "rear nameplate", "left mounting bracket")[index % 4]
        passages = (
            f"{code} {family}, indicator meanings. The STATUS lamp shows steady amber (orange) when the condition is {steady_state}. This steady state has a different meaning from a flashing amber light.",
            f"{code} control panel, intermittent signals. Flashing amber STATUS means {blink_state}. An unblinking orange lamp is listed separately in the manual.",
            f"{code} control panel. The green {ready_label} lamp confirms that the unit is ready for service. The orange STATUS indicator and the red STOP indicator describe other states.",
            f"{code} service schedule. The {filter_part} is the filter listed in the preventive service plan. Its planned service interval is {interval} operating hours. Indicator meanings are described in the control panel section.",
            f"{code} identification. Read the unique unit serial number on the {location}. The equipment family and revision are printed nearby.",
            f"{code} introduction. This fictional {family} training guide covers identification, panel lamps, a filter and service schedules. Topics include amber signals, readiness, service intervals and serial numbers.",
        )
        observations = (
            f"{code}, STATUS, orange indicator", f"{code}, STATUS, orange indicator",
            f"{code}, control panel", f"{code}, filter housing", f"{code}, equipment label",
        )
        templates = TRAIN_QUESTIONS if split == "train" else TEST_QUESTIONS
        for language, questions in templates.items():
            for target, question in enumerate(questions):
                # The passage at target was generated from the fact requested by this template.
                cases.append(Case(
                    f"{code}-{language}-{TOPICS[target]}", split, language, question.format(code=code),
                    observations[target], passages, tuple(int(i == target) for i in range(len(passages))),
                ))
    return cases
