"""Curated Turkish-first engineering task-routing corpus for Conductor v1."""

from __future__ import annotations

import random

from neural_network.evaluation.benchmark import BenchmarkCase

_CODING_SUBJECTS = (
    "Python fonksiyonu",
    "unit test",
    "Pydantic modeli",
    "FastAPI endpointi",
    "CLI komutu",
    "SQLite sorgu sınıfı",
    "BPE tokenizer metodu",
    "veri yükleyici sınıfı",
    "async HTTP istemcisi",
    "JSON dönüştürücü fonksiyon",
)
_CODING_ACTIONS = (
    "yaz",
    "oluştur",
    "geliştir",
    "refactor et",
    "ekle",
    "yeniden düzenle",
    "tip etiketleriyle kodla",
    "modüler hale getir",
)

_DEBUG_ERRORS = (
    "ZeroDivisionError",
    "SyntaxError",
    "AttributeError",
    "KeyError",
    "TypeError",
    "ValueError",
    "AssertionError",
    "ImportError",
    "TimeoutError",
    "CUDA out of memory",
)
_DEBUG_ACTIONS = (
    "hatasını düzelt",
    "hatasının nedenini bul ve onar",
    "yüzünden kırılan pytest testini geçir",
    "sorununu gider",
    "çökmesini ayıkla",
    "traceback çıktısını inceleyip çöz",
    "hatasını adım adım debug et",
)

_REPO_TARGETS = (
    "proje klasör yapısını",
    "bağımlılık grafiğini",
    "import döngülerini",
    "AST sembol tablosunu",
    "modül mimarisini",
    "değişikliğin etki alanını",
    "git geçmişini ve test kapsamını",
    "paket bağımlılıklarını",
    "sınıf ve fonksiyon listesini",
    "giriş noktalarını ve yapılandırmayı",
)
_REPO_ACTIONS = (
    "analiz et",
    "çıkar",
    "incele",
    "raporla",
    "özetle",
    "haritala",
    "tara",
)

_MATH_TOPICS = (
    "softmax türevini",
    "çapraz entropi loss gradyanını",
    "matris çarpımı boyutlarını",
    "Jacobian matrisini",
    "Hessian pozitif tanımlılığını",
    "Kalman filtresi güncelleme denklemini",
    "RoPE rotasyon matrisini",
    "kosinüs öğrenme oranı eğrisini",
    "RMSNorm normalizasyon formülünü",
    "perplexity ve log-olasılık ilişkisini",
)
_MATH_ACTIONS = (
    "hesapla",
    "ispatla",
    "türet",
    "adım adım çöz",
    "matematiksel olarak açıkla",
    "formülünü çıkar",
    "sayısal örnekle göster",
)

_GENERAL_TOPICS = (
    "Transformer mimarisi",
    "yerel yapay zeka güvenliği",
    "makine öğrenmesinde overfitting",
    "yazılım mühendisliğinde temiz mimari",
    "versiyon kontrolü ve branch stratejisi",
    "GPU VRAM optimizasyonu",
    "yapay sinir ağlarında normalizasyon",
    "otonom ajan iş akışı",
    "dokümantasyon disiplini",
    "deney günlüğü tutma",
)
_GENERAL_ACTIONS = (
    "nedir kısaca açıkla",
    "hakkında özet bilgi ver",
    "neden önemlidir anlat",
    "temel kavramlarını sırala",
    "avantaj ve dezavantajlarını karşılaştır",
    "nasıl çalışır sade bir dille özetle",
)


_CODING_PREFIXES = (
    "Yeni bir",
    "Projeye",
    "Mevcut kodda",
    "Temiz bir şekilde",
    "Hızlıca",
    "Modüler bir",
)
_DEBUG_PREFIXES = (
    "Kodda çıkan",
    "Testlerdeki",
    "Çalışırken oluşan",
    "Fonksiyondaki",
    "Uygulamada görülen",
    "Birim testte patlayan",
)
_REPO_PREFIXES = (
    "Bu deponun",
    "Klasördeki",
    "Projenin",
    "Kod tabanındaki",
    "Repodaki tüm",
)
_MATH_PREFIXES = (
    "Lütfen",
    "Bana",
    "Adım adım",
    "Teorik olarak",
    "Denklemlerle",
)
_GENERAL_PREFIXES = (
    "",
    "Kısaca",
    "Genel olarak",
    "Sade bir dille",
    "Mühendislik açısından",
)


def format_conductor_example(prompt: str, route: str) -> str:
    """Format a single routing example matching ``CustomTransformerProvider`` prompt layout."""
    return f"USER: {prompt.strip()}\nASSISTANT: ROUTE: {route.strip()}\n"


def build_turkish_conductor_corpus(*, seed: int = 42) -> list[str]:
    """Generate a balanced Turkish-first routing corpus across all 5 canonical routes."""
    docs: list[str] = []

    for subj in _CODING_SUBJECTS:
        for act in _CODING_ACTIONS:
            for prefix in _CODING_PREFIXES[:3]:
                docs.append(format_conductor_example(f"{prefix} {subj} {act}.", "coding"))
            docs.append(format_conductor_example(f"{subj} {act}", "coding"))

    for err in _DEBUG_ERRORS:
        for act in _DEBUG_ACTIONS:
            for prefix in _DEBUG_PREFIXES[:3]:
                docs.append(format_conductor_example(f"{prefix} {err} {act}.", "debugging"))
            docs.append(format_conductor_example(f"{err} {act}", "debugging"))

    for target in _REPO_TARGETS:
        for act in _REPO_ACTIONS:
            for prefix in _REPO_PREFIXES[:3]:
                docs.append(
                    format_conductor_example(f"{prefix} {target} {act}.", "repository_analysis")
                )
            docs.append(format_conductor_example(f"{target} {act}", "repository_analysis"))

    for topic in _MATH_TOPICS:
        for act in _MATH_ACTIONS:
            for prefix in _MATH_PREFIXES[:3]:
                docs.append(
                    format_conductor_example(f"{prefix} {topic} {act}.", "mathematical_reasoning")
                )
            docs.append(format_conductor_example(f"{topic} {act}", "mathematical_reasoning"))

    for topic in _GENERAL_TOPICS:
        for act in _GENERAL_ACTIONS:
            for prefix in _GENERAL_PREFIXES[:3]:
                text = f"{prefix} {topic} {act}.".strip()
                docs.append(format_conductor_example(text, "general"))
            docs.append(format_conductor_example(f"{topic} {act}", "general"))

    rng = random.Random(seed)
    rng.shuffle(docs)
    return docs


def build_held_out_benchmark_cases() -> list[BenchmarkCase]:
    """Return 15 unseen Turkish prompts (3 per route) absent from training templates."""
    pairs: list[tuple[str, str, str]] = [
        # coding
        (
            "coding_1",
            "Kullanıcı kayıtları için yeni bir Python doğrulayıcı fonksiyon yaz",
            "coding",
        ),
        ("coding_2", "CSV okuyan modüler bir yardımcı sınıf oluştur", "coding"),
        ("coding_3", "Mevcut loglama modülünü daha temiz olacak şekilde refactor et", "coding"),
        # debugging
        ("debug_1", "Çalışma anında patlayan IndexError hatasını düzelt", "debugging"),
        ("debug_2", "Kırılan birim testteki RuntimeError çökmesini ayıkla", "debugging"),
        ("debug_3", "Fonksiyonun yanlış sonuç döndüren bug sorununu gider", "debugging"),
        # repository_analysis
        (
            "repo_1",
            "Depodaki tüm Python modüllerinin bağımlılık grafiğini analiz et",
            "repository_analysis",
        ),
        (
            "repo_2",
            "Kod tabanındaki import döngülerini ve etki alanını raporla",
            "repository_analysis",
        ),
        ("repo_3", "Projenin dosya ağacını ve sınıf mimarisini incele", "repository_analysis"),
        # mathematical_reasoning
        (
            "math_1",
            "Geri yayılım sırasında ağırlık gradyanı formülünü adım adım türet",
            "mathematical_reasoning",
        ),
        (
            "math_2",
            "İki matrisin çarpımında özdeğer ve Jacobian ilişkisini ispatla",
            "mathematical_reasoning",
        ),
        (
            "math_3",
            "Lineer cebirde norm ve loss fonksiyonu türevini hesapla",
            "mathematical_reasoning",
        ),
        # general
        ("gen_1", "Dil modellerinde dikkat mekanizması nedir kısaca açıkla", "general"),
        ("gen_2", "Yerel yapay zeka asistanının gizlilik avantajlarını anlat", "general"),
        ("gen_3", "Yazılım test piramidi kavramlarını sade bir dille özetle", "general"),
    ]

    cases: list[BenchmarkCase] = []
    for name, prompt, route in pairs:
        cases.append(
            BenchmarkCase(
                name=name,
                prompt=f"USER: {prompt}\nASSISTANT:",
                expected_substrings=(f"ROUTE: {route}",),
                max_new_tokens=16,
            )
        )
    return cases
