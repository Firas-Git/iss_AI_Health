"""
scripts/seed_demo_index.py

Seeds the vector index with real Tunisian OHS regulatory excerpts so the
full RAG pipeline can be tested without PDF files.

Run from the project root:
    python scripts/seed_demo_index.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.embeddings.embedder import Embedder
from backend.embeddings.indexer import build_index

logger = get_logger("seed_demo_index")

# ── Sample regulatory chunks ──────────────────────────────────────────────────
DEMO_CHUNKS = [
    {
        "chunk_id": "code_travail_p1_c0",
        "source": "Code du Travail Tunisien",
        "source_path": "demo",
        "page_number": 1,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Article 152 du Code du Travail Tunisien : Tout accident survenu à un "
            "travailleur par le fait ou à l'occasion du travail est considéré comme "
            "accident du travail. L'employeur est tenu de déclarer tout accident du "
            "travail à l'inspection du travail et à la Caisse Nationale de Sécurité "
            "Sociale (CNSS) dans un délai de 48 heures à compter du jour où il en a "
            "eu connaissance, les dimanches et jours fériés non compris."
        ),
    },
    {
        "chunk_id": "code_travail_p2_c0",
        "source": "Code du Travail Tunisien",
        "source_path": "demo",
        "page_number": 2,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Article 152 bis : L'employeur est tenu d'assurer la sécurité et de "
            "protéger la santé physique et mentale des travailleurs de l'entreprise. "
            "Il doit mettre en place des mesures de prévention des risques "
            "professionnels, assurer l'information et la formation des travailleurs "
            "et mettre en place une organisation et des moyens adaptés."
        ),
    },
    {
        "chunk_id": "code_travail_p3_c0",
        "source": "Code du Travail Tunisien",
        "source_path": "demo",
        "page_number": 3,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Article 153 : Les équipements de protection individuelle (EPI) doivent "
            "être fournis gratuitement par l'employeur à tous les travailleurs "
            "exposés à des risques professionnels. L'employeur est tenu de veiller "
            "au port effectif de ces équipements et à leur entretien régulier. "
            "Le port des EPI est obligatoire pour tout travailleur exposé à un "
            "risque identifié."
        ),
    },
    {
        "chunk_id": "decret_medecine_travail_c0",
        "source": "Décret n°95-1123 relatif à la médecine du travail",
        "source_path": "demo",
        "page_number": 1,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Décret n°95-1123 du 28 juin 1995 : Tout travailleur doit bénéficier "
            "d'une visite médicale d'embauche avant sa prise de poste effective. "
            "Des visites médicales périodiques annuelles sont obligatoires pour "
            "l'ensemble des travailleurs. Pour les travailleurs exposés à des "
            "risques particuliers, la fréquence des visites est portée à une "
            "visite tous les six mois."
        ),
    },
    {
        "chunk_id": "decret_medecine_travail_c1",
        "source": "Décret n°95-1123 relatif à la médecine du travail",
        "source_path": "demo",
        "page_number": 2,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Le médecin du travail est habilité à proposer des mesures individuelles "
            "telles que des mutations ou des transformations de postes, justifiées "
            "par des considérations relatives notamment à l'âge, à la résistance "
            "physique ou à l'état de santé des travailleurs. L'employeur est tenu "
            "de prendre en considération ces propositions et, en cas de refus, "
            "de faire connaître les motifs qui s'opposent à ce qu'il y soit donné "
            "suite."
        ),
    },
    {
        "chunk_id": "oit_convention_155_c0",
        "source": "Convention OIT n°155 — Sécurité et santé des travailleurs",
        "source_path": "demo",
        "page_number": 1,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Convention OIT n°155 (1981) sur la sécurité et la santé des "
            "travailleurs : Tout Membre doit, en consultation avec les organisations "
            "d'employeurs et de travailleurs les plus représentatives, formuler, "
            "mettre en application et réexaminer périodiquement une politique "
            "nationale cohérente en matière de sécurité et de santé des travailleurs "
            "et du milieu de travail. Cette politique a pour objet de prévenir les "
            "accidents et les atteintes à la santé qui résultent du travail."
        ),
    },
    {
        "chunk_id": "oit_convention_155_c1",
        "source": "Convention OIT n°155 — Sécurité et santé des travailleurs",
        "source_path": "demo",
        "page_number": 3,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Article 16 de la Convention OIT n°155 : Les employeurs doivent être "
            "tenus de s'assurer que, dans la mesure où cela est raisonnable et "
            "pratiquement réalisable, les lieux de travail, les machines, le "
            "matériel et les procédés de travail placés sous leur contrôle sont "
            "sûrs et sans risque pour la santé. Les agents chimiques, physiques "
            "et biologiques placés sous leur contrôle sont sans risque pour la santé."
        ),
    },
    {
        "chunk_id": "jort_2022_c0",
        "source": "JORT — Arrêté du 18 mars 2022",
        "source_path": "demo",
        "page_number": 5,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "Arrêté du Ministre des Affaires Sociales du 18 mars 2022 fixant la "
            "liste des maladies professionnelles : Sont reconnues comme maladies "
            "professionnelles, les maladies désignées dans les tableaux annexés au "
            "présent arrêté. Ces tableaux précisent pour chaque maladie : la nature "
            "du travail susceptible de la provoquer, le délai de prise en charge "
            "et la liste indicative des principaux travaux exposants."
        ),
    },
    {
        "chunk_id": "jort_ar_c0",
        "source": "مجلة الشغل التونسية",
        "source_path": "demo",
        "page_number": 1,
        "chunk_index": 0,
        "language": "ar",
        "text": (
            "الفصل 152 من مجلة الشغل التونسية: يعتبر حادث شغل كل حادث يقع للعامل "
            "بسبب العمل أو بمناسبته. يلتزم صاحب العمل بالتصريح بكل حادث شغل "
            "لدى مفتشية الشغل والصندوق الوطني للضمان الاجتماعي في أجل 48 ساعة "
            "من تاريخ اطلاعه على الحادث، دون احتساب أيام الأحد والعطل الرسمية."
        ),
    },
    {
        "chunk_id": "jort_ar_c1",
        "source": "مجلة الشغل التونسية",
        "source_path": "demo",
        "page_number": 2,
        "chunk_index": 0,
        "language": "ar",
        "text": (
            "الفصل 152 مكرر: يلتزم صاحب العمل بضمان سلامة العمال وحماية صحتهم "
            "الجسدية والعقلية. ويجب عليه وضع تدابير للوقاية من الأخطار المهنية "
            "وتوفير المعلومات والتكوين اللازمين للعمال وتهيئة التنظيم والوسائل "
            "الملائمة لتحقيق ذلك."
        ),
    },
    {
        "chunk_id": "who_guidelines_c0",
        "source": "OMS — Directives sur la santé au travail",
        "source_path": "demo",
        "page_number": 1,
        "chunk_index": 0,
        "language": "fr",
        "text": (
            "L'Organisation Mondiale de la Santé (OMS) recommande que tout "
            "travailleur exposé à des substances chimiques dangereuses bénéficie "
            "d'une surveillance médicale spécifique comprenant : des examens "
            "biologiques réguliers, le dosage des marqueurs d'exposition, et un "
            "suivi longitudinal de l'état de santé. Les employeurs doivent "
            "maintenir un registre de toutes les expositions professionnelles."
        ),
    },
]


def main():
    settings.processed_data_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    # Save chunks.json so ingest_pipeline.load_chunks() can find them
    chunks_path = settings.processed_data_dir / "chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(DEMO_CHUNKS, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(DEMO_CHUNKS)} demo chunks → {chunks_path}")

    # Embed + index
    logger.info("Loading embedding model (first run downloads ~400 MB)...")
    embedder = Embedder()
    embeddings = embedder.embed_chunks(DEMO_CHUNKS)
    build_index(embeddings, DEMO_CHUNKS, index_dir=settings.index_dir)

    logger.info("=" * 50)
    logger.info(f"Demo index ready — {len(DEMO_CHUNKS)} chunks indexed.")
    logger.info("Restart the backend and try the chatbot.")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
