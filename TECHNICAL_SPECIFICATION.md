# PERSONAL ENGINEERING AI
## Teknik Proje Şartnamesi — v1.0

**Proje türü:** Yerel kişisel yapay zekâ ve otonom yazılım geliştirme sistemi  
**Geliştirme stratejisi:** Paralel — Personal Engineering Agent + From-Scratch Neural Network  
**Kodlama ajanı:** Full autonomy  
**Hafıza kapsamı:** Everything (izin verilen teknik çalışma alanları)  
**Birincil dil:** Python  
**Donanım hedefi:** RTX 4050 6 GB VRAM, 16 GB RAM

---

# 1. Projenin amacı

Personal Engineering AI; kullanıcının teknik çalışmalarını anlayan, geçmiş projelerini hatırlayan, kod geliştirebilen ve performansını ölçerek iyileştirilebilen kişisel bir mühendislik asistanıdır.

Bu sistem yalnızca sohbet botu veya RAG tabanlı doküman arama aracı değildir.

Temel yetenekler:

1. Kullanıcının teknik profilini, hedeflerini, çalışma tercihlerini ve yetkinliklerini modellemek.
2. İzin verilen teknik çalışma alanlarındaki değişiklikleri takip etmek.
3. GitHub depolarını klonlamak, analiz etmek ve proje mimarisini çıkarmak.
4. Kod yazmak, mevcut kodu düzenlemek ve refactoring yapmak.
5. Kodları kontrollü bir ortamda çalıştırmak.
6. Unit, integration ve özel doğrulama testleri oluşturmak ve çalıştırmak.
7. Hataları analiz edip düzeltme döngüsünü tekrarlamak.
8. Önceki projelerden, hatalardan ve başarılı çözümlerden deneyim hafızası oluşturmak.
9. Geçmiş kararlara dayanarak teknik öneriler sunmak.
10. Kendi geliştirilen Transformer modelini zamanla sisteme entegre etmek.

## 1.1 Başarı tanımı

Sistem aşağıdaki akışı güvenilir şekilde tamamlayabilmelidir:

- Bir GitHub veya yerel depo içe aktarabilmek.
- Depodaki dosya ve modüllerin ilişkilerini analiz edebilmek.
- İstenen bir özelliği mevcut mimariye uygun geliştirebilmek.
- Değişiklikleri izole bir çalışma dalında yapabilmek.
- İlgili testleri çalıştırabilmek.
- Hata oluştuğunda nedenini analiz edip düzeltmeyi deneyebilmek.
- Değişiklikleri ve test sonuçlarını raporlayabilmek.
- Doğrulanmış teknik bilgileri hafızaya kaydedebilmek.
- Yeni oturumda geçmiş teknik kararları geri çağırabilmek.
- Model sürümlerini sabit benchmark testleriyle değerlendirebilmek.

Kodun yalnızca çalışması başarı sayılmaz. Doğruluk, güvenlik, performans, bakım kolaylığı ve test kapsamı da değerlendirilir.

---

# 2. Genel sistem mimarisi

```text
                 USER INTERFACE
                       |
                       v
              ORCHESTRATOR / CORE
                       |
          +------------+------------+
          |            |            |
          v            v            v
      MEMORY       AGENT ENGINE   MODEL ROUTER
          |            |            |
          |            v            |
          |       REPO ANALYZER     |
          |            |            |
          |       CODING AGENT      |
          |            |            |
          |       TOOL EXECUTOR     |
          |            |            |
          |       TEST ENGINE       |
          |            |            |
          +------ EXPERIENCE -------+
                       |
                       v
               EVALUATION ENGINE
                       |
                       v
                LEARNING PIPELINE
                       |
             +---------+---------+
             |                   |
             v                   v
        MEMORY UPDATE       MODEL TRAINING
```

## 2.1 Core / Orchestrator

Sistemin merkezi kontrol katmanıdır.

Sorumlulukları:

- Kullanıcı isteğini almak.
- İsteği görev türüne ayırmak.
- Görevin hangi modüller tarafından gerçekleştirileceğini belirlemek.
- Agent, Memory, Model Router ve Tool Executor arasındaki iletişimi yönetmek.
- Görev durumunu takip etmek.
- Hata ve zaman aşımı yönetimini gerçekleştirmek.
- İşlem geçmişini kaydetmek.

Orchestrator doğrudan kod yazmamalıdır. Kod yazma Coding Agent'a aittir.

Görev durumları:

```text
PENDING
ANALYZING
PLANNING
EXECUTING
TESTING
REVISING
COMPLETED
FAILED
CANCELLED
AWAITING_APPROVAL
```

Her görev benzersiz bir `task_id` taşımalıdır.

## 2.2 Agent Engine

Alt modüller:

- Task Planner
- Repository Analyzer
- Context Builder
- Coding Agent
- Code Reviewer
- Debugging Agent
- Test Generator
- Result Analyzer

### Task Planner

Kullanıcı isteğini küçük ve uygulanabilir görevlere böler.

Örnek:

```text
User:
ANN projemde Adam optimizer'a gradient clipping ekle.

Plan:
1. Repository yapısını analiz et.
2. Optimizer modülünü bul.
3. Mevcut Adam implementasyonunu incele.
4. Gradient clipping stratejisini belirle.
5. Kod değişikliğini uygula.
6. Unit test oluştur.
7. Gradient değerlerini doğrula.
8. Mevcut testleri çalıştır.
9. Sonuçları raporla.
10. Teknik kararı hafızaya kaydet.
```

Planner gereksiz dosya değişikliklerini ve kapsam dışı işleri önlemelidir.

### Repository Analyzer

Bir depoyu yalnızca dosya isimlerinden anlamaya çalışmamalıdır.

Analiz kapsamı:

- Dosya ve klasör yapısı
- Python modülleri
- Import ilişkileri
- Class ve function tanımları
- Çağrı grafikleri
- Dependency ilişkileri
- README ve dokümantasyon
- Test altyapısı
- Git geçmişi
- Konfigürasyon dosyaları

Önerilen araçlar:

- Python `ast`
- Tree-sitter
- Git CLI veya GitPython
- NetworkX (gerektiğinde)
- Ripgrep

İlk sürüm Python odaklı geliştirilecek; mimari ileride C/C++, MATLAB ve diğer dilleri destekleyebilecek şekilde tasarlanmalıdır.

### Coding Agent

Kod üretme ve değiştirme işlemlerinden sorumludur.

Gerekli özellikler:

- Mevcut kod stilini takip etme
- Mevcut mimariyi koruma
- Küçük ve kontrollü değişiklikler yapma
- Gereksiz dosya oluşturmama
- Hata ayıklama
- Refactoring
- Test yazma
- Kod açıklamalarını güncelleme
- Değişiklikleri açıklama

Coding Agent modelden bağımsız olmalıdır. İlk aşamada güçlü bir hazır kodlama modeli kullanılabilir. Daha sonra özel yerel Transformer aynı arayüze bağlanır.

### Debugging Agent

İşleyiş:

1. Hata çıktısını al.
2. Hatanın meydana geldiği kodu bul.
3. İlgili fonksiyonları ve çağrı ilişkilerini analiz et.
4. Olası nedenleri sırala.
5. Hipotezleri test et.
6. Düzeltmeyi uygula.
7. Aynı testi tekrar çalıştır.
8. Önceki ve sonraki sonuçları karşılaştır.
9. Sonucu hafızaya kaydet.

Aynı başarısız çözüm sınırsız tekrarlanmamalıdır. Her deneme için değişen hipotez ve sonuç kaydedilmelidir.

## 2.3 Tool Executor

Ajanın araç kullandığı katmandır.

Başlangıç araçları:

- File Reader
- File Writer
- File Search
- Terminal
- Python Executor
- Git
- Test Runner
- Package Inspector
- Documentation Search
- GitHub Repository Importer

Her araç için girdi/çıktı şeması, timeout, izin seviyesi, loglama ve hata yönetimi tanımlanmalıdır.

Ajan doğrudan işletim sistemi üzerinde sınırsız komut çalıştırmamalıdır.

## 2.4 Memory System

Hafıza dört ana bölümden oluşur.

### A. Identity Memory

Kullanıcının uzun vadeli teknik profilini tutar:

- Eğitim ve teknik altyapı
- Bildiği programlama dilleri
- Matematik ve mühendislik yetkinlikleri
- Kariyer hedefleri
- Öğrenme tercihleri
- Geliştirme ortamları
- Donanım kısıtları

Bilgiler değişebilir. Her kayıt için kaynak ve son doğrulama tarihi tutulmalıdır.

### B. Project Memory

Projelerin teknik durumunu tutar:

- Projenin amacı
- Mimari
- Modüller
- Kullanılan algoritmalar
- Veri setleri
- Model konfigürasyonları
- Başarılı ve başarısız deneyler
- Teknik kararlar
- Açık problemler
- Son çalışma durumu

### C. Episodic Memory

Geçmiş işlemlerin kronolojik kaydıdır.

Örnek:

```text
Date: 2026-12-17
Project: ANN
Task: Adam optimizer debugging

Problem:
Gradient values were unstable in some iterations.

Action:
Gradient clipping was implemented.

Test:
Numerical gradient comparison passed.

Result:
The optimizer behaved more consistently.

Verification:
Verified by test.
```

### D. Skill Memory

Tekrar kullanılabilir teknik yöntemleri saklar:

- Gradient checking
- Numerical stability debugging
- PyTorch training optimization
- YOLO dataset analysis
- Object detection evaluation
- Repository architecture analysis

Skill Memory tek bir projeye bağlı olmayan genel teknik deneyimlerden oluşmalıdır.

## 2.5 Model Router

Birden fazla modelin görev türüne göre seçilmesini sağlar.

| Görev | Model türü |
|---|---|
| Repository analysis | Coding model |
| Python code generation | Coding model |
| Matematiksel açıklama | Reasoning model |
| Embedding | Embedding model |
| Hafıza sınıflandırma | Küçük yerel model |
| Kendi Transformer modelin | Experimental backend |

Önerilen arayüz:

```python
from abc import ABC, abstractmethod

class ModelProvider(ABC):
    @abstractmethod
    def generate(self, messages, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self):
        raise NotImplementedError
```

İlk sürümde External API Provider ve Local Model Provider desteklenmelidir. Daha sonra Custom Transformer Provider eklenir.

---

# 3. Kendi modelini geliştirme kolu

Bu kol hazır bir LLM'yi indirip kullanmak yerine kendi Transformer mimarini kurup eğitmeni sağlar.

## 3.1 Eğitim hedefi

İlk hedef GPT seviyesinde genel amaçlı model değildir.

İlk hedef:

- Tokenizer geliştirmek
- Decoder-only Transformer oluşturmak
- Eğitim döngüsünü yazmak
- Dataset pipeline oluşturmak
- Modelin öğrenme kapasitesini ölçmek
- Küçük kod ve teknik metin veri setlerinde deney yapmak
- Modeli Agent Engine'e bağlamak

## 3.2 Model modülleri

```text
neural_network/
├── tokenizer/
│   ├── tokenizer.py
│   ├── vocabulary.py
│   └── bpe.py
├── data/
│   ├── dataset_loader.py
│   ├── preprocessing.py
│   ├── data_validation.py
│   └── batching.py
├── architecture/
│   ├── embedding.py
│   ├── positional_encoding.py
│   ├── attention.py
│   ├── transformer_block.py
│   ├── feed_forward.py
│   └── decoder.py
├── training/
│   ├── trainer.py
│   ├── loss.py
│   ├── optimizer.py
│   ├── scheduler.py
│   └── checkpoint.py
├── evaluation/
│   ├── perplexity.py
│   ├── benchmark.py
│   └── generation_test.py
└── inference/
    ├── sampler.py
    └── generate.py
```

## 3.3 Eğitim sırası

1. Tokenizer ve vocabulary
2. Embedding
3. Positional encoding
4. Self-attention
5. Multi-head attention
6. Feed-forward network
7. Residual connections
8. Layer normalization
9. Transformer block
10. Decoder-only Transformer
11. Causal language modeling
12. Cross-entropy loss
13. Backpropagation ve optimizer
14. Training loop
15. Validation
16. Checkpointing
17. Inference
18. Benchmark

İlk deneylerde küçük model ve küçük veri seti kullanılmalıdır. Model boyutu, veri miktarı ve eğitim süresi ölçülmeden artırılmamalıdır.

## 3.4 Donanım stratejisi

RTX 4050 6 GB VRAM ve 16 GB RAM ile küçük ölçekli Transformer deneyleri gerçekçidir. Büyük bir LLM'yi sıfırdan eğitmek bu donanımla gerçekçi değildir.

- Küçük modeller yerel GPU üzerinde eğitilir.
- Veri hazırlama ve bazı CPU işlemleri yerel yapılır.
- Daha büyük deneyler gerektiğinde Colab veya GPU sunucusu kullanılır.
- Model boyutu, batch size, sequence length ve VRAM tüketimi ölçülür.
- Her deneyin konfigürasyonu kaydedilir.

PyTorch kullanılabilir. PyTorch kullanılması mimarinin hazır olduğu anlamına gelmez. Transformer katmanları, eğitim döngüsü, tokenizer ve model ağırlıkları kendin geliştirilebilir.

## 3.5 Sürekli öğrenme politikası

Model her kullanıcı işleminden sonra otomatik olarak ağırlık güncellememelidir.

Üç süreç ayrılmalıdır:

1. **Anlık hafıza güncellemesi:** Doğrulanmış proje bilgileri ve teknik kararlar hafızaya kaydedilir.
2. **Eğitim verisi biriktirme:** Kaliteli kod örnekleri, düzeltmeler ve değerlendirilmiş görev kayıtları eğitim kuyruğuna eklenir.
3. **Toplu model eğitimi:** Yeterli kaliteli veri oluştuğunda ayrı eğitim çalıştırılır. Yeni model benchmark testlerinden geçmeden aktif modele geçirilmez.

Başarısız denemeler de kaydedilir; ancak doğrulanmamış kod doğrudan kaliteli eğitim verisi sayılmaz.

---

# 4. Repository ve kod geliştirme mimarisi

Her proje için ayrı workspace oluşturulmalıdır.

```text
workspace/
├── projects/
│   ├── ann/
│   ├── tekno_iha/
│   └── personal_ai/
├── imported_repositories/
├── agent_workspaces/
│   ├── task_001/
│   └── task_002/
└── sandbox/
```

## 4.1 Görev yürütme döngüsü

```text
USER REQUEST
     |
     v
TASK PLANNING
     |
     v
REPOSITORY ANALYSIS
     |
     v
CONTEXT CONSTRUCTION
     |
     v
CODE GENERATION
     |
     v
SANDBOX EXECUTION
     |
     v
TESTING
     |
     v
EVALUATION
     |
  +--+----------------+
  |                   |
PASS                FAIL
  |                   |
  v                   v
REPORT             DEBUGGING
  |                   |
  v                   v
MEMORY UPDATE      CODE REVISION
  |                   |
  v                   +----> TESTING
COMPLETED
```

## 4.2 Otonomi seviyesi

Ajan normal geliştirme işlemlerinde otonom olmalıdır:

- Kod okuma
- Kod yazma
- İzin verilen workspace içinde dosya düzenleme
- Yeni test oluşturma
- Test çalıştırma
- Hata ayıklama
- Yeni Git branch oluşturma
- Değişiklikleri karşılaştırma
- Teknik rapor hazırlama

Aşağıdaki işlemler kullanıcı onayı gerektirir:

- Dosya veya klasörleri kalıcı silme
- Git push
- Pull request veya dışarıya kod gönderme
- Ana branch üzerinde değişiklik yapma
- Sistem genelinde paket kurma
- Güvenlik ayarlarını değiştirme
- Kişisel dosyalara erişim
- Gizli anahtarları veya kimlik bilgilerini kullanma
- Ağ üzerinden dış servislere veri gönderme

Her görevde checkpoint tutulmalıdır.

## 4.3 Kod doğrulama sistemi

| Test türü | Amaç |
|---|---|
| Syntax test | Sözdizimi hatalarını bulmak |
| Unit test | Fonksiyonları ayrı doğrulamak |
| Integration test | Modüllerin birlikte çalışmasını kontrol etmek |
| Regression test | Önceden çalışan özelliklerin bozulmadığını doğrulamak |
| Numerical test | Matematiksel sonuçları kontrol etmek |
| Performance test | Hız ve kaynak kullanımını ölçmek |
| Security test | Riskli işlemleri ve açıkları tespit etmek |

Mühendislik projelerinde referans sonuçlar kullanılmalıdır.

Örnekler:

- ANN gradient checking
- Tensor shape doğrulaması
- Optimizasyon algoritması karşılaştırması
- Fiziksel modelin referans çözümle karşılaştırılması
- CV modelinin mAP, precision ve recall değerleri
- Bellek ve işlem süresi ölçümleri

Ajanın kendi yazdığı kodu kendi açıklamasıyla doğrulaması yeterli değildir. Mümkün olduğunda bağımsız testler, bilinen referanslar ve ayrı evaluator kullanılmalıdır.

---

# 5. Veri mimarisi

İlk prototipte SQLite kullanılacaktır. Sistem büyüdüğünde PostgreSQL ve pgvector'a geçiş desteklenmelidir.

Veri katmanı uygulamanın geri kalanından soyutlanmalıdır.

## 5.1 Temel tablolar

### users

```sql
CREATE TABLE users (
    id TEXT PRIMARY KEY,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL
);
```

### user_profiles

```sql
CREATE TABLE user_profiles (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    profile_type TEXT NOT NULL,
    content TEXT NOT NULL,
    confidence REAL,
    source TEXT,
    verified_at DATETIME,
    updated_at DATETIME NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id)
);
```

`profile_type` örnekleri: `technical_skill`, `learning_preference`, `career_goal`, `hardware`, `development_environment`.

### projects

```sql
CREATE TABLE projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    root_path TEXT,
    repository_url TEXT,
    project_type TEXT,
    status TEXT,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL
);
```

### project_decisions

```sql
CREATE TABLE project_decisions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT,
    alternatives TEXT,
    status TEXT,
    evidence TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id)
);
```

### tasks

```sql
CREATE TABLE tasks (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    title TEXT NOT NULL,
    description TEXT,
    status TEXT NOT NULL,
    priority INTEGER,
    created_at DATETIME NOT NULL,
    completed_at DATETIME,
    FOREIGN KEY(project_id) REFERENCES projects(id)
);
```

### task_events

```sql
CREATE TABLE task_events (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(task_id) REFERENCES tasks(id)
);
```

### memories

```sql
CREATE TABLE memories (
    id TEXT PRIMARY KEY,
    memory_type TEXT NOT NULL,
    project_id TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_type TEXT,
    source_id TEXT,
    confidence REAL,
    verification_status TEXT,
    importance REAL,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    last_accessed_at DATETIME,
    FOREIGN KEY(project_id) REFERENCES projects(id)
);
```

`memory_type`: `identity`, `project`, `episodic`, `skill`.

`verification_status`: `unverified`, `inferred`, `verified`, `rejected`, `outdated`.

### memory_relations

```sql
CREATE TABLE memory_relations (
    id TEXT PRIMARY KEY,
    source_memory_id TEXT NOT NULL,
    target_memory_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    FOREIGN KEY(source_memory_id) REFERENCES memories(id),
    FOREIGN KEY(target_memory_id) REFERENCES memories(id)
);
```

### repository_files

```sql
CREATE TABLE repository_files (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT,
    file_hash TEXT,
    indexed_at DATETIME,
    FOREIGN KEY(project_id) REFERENCES projects(id)
);
```

### code_symbols

```sql
CREATE TABLE code_symbols (
    id TEXT PRIMARY KEY,
    file_id TEXT NOT NULL,
    symbol_name TEXT NOT NULL,
    symbol_type TEXT,
    start_line INTEGER,
    end_line INTEGER,
    signature TEXT,
    FOREIGN KEY(file_id) REFERENCES repository_files(id)
);
```

### code_relations

```sql
CREATE TABLE code_relations (
    id TEXT PRIMARY KEY,
    source_symbol_id TEXT NOT NULL,
    target_symbol_id TEXT NOT NULL,
    relation_type TEXT NOT NULL
);
```

### experiments

```sql
CREATE TABLE experiments (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    experiment_name TEXT NOT NULL,
    configuration TEXT,
    dataset_reference TEXT,
    metrics TEXT,
    result_summary TEXT,
    status TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(project_id) REFERENCES projects(id)
);
```

### agent_runs

```sql
CREATE TABLE agent_runs (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    model_provider TEXT,
    model_name TEXT,
    prompt_version TEXT,
    status TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    duration_ms INTEGER,
    result_summary TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(task_id) REFERENCES tasks(id)
);
```

### tool_executions

```sql
CREATE TABLE tool_executions (
    id TEXT PRIMARY KEY,
    agent_run_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    input_summary TEXT,
    output_summary TEXT,
    exit_code INTEGER,
    duration_ms INTEGER,
    permission_level TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(agent_run_id) REFERENCES agent_runs(id)
);
```

### evaluations

```sql
CREATE TABLE evaluations (
    id TEXT PRIMARY KEY,
    agent_run_id TEXT NOT NULL,
    evaluation_type TEXT NOT NULL,
    score REAL,
    passed BOOLEAN,
    details TEXT,
    created_at DATETIME NOT NULL,
    FOREIGN KEY(agent_run_id) REFERENCES agent_runs(id)
);
```

### training_examples

```sql
CREATE TABLE training_examples (
    id TEXT PRIMARY KEY,
    source_task_id TEXT,
    example_type TEXT NOT NULL,
    input_data TEXT NOT NULL,
    target_data TEXT,
    quality_score REAL,
    verification_status TEXT,
    included_in_training BOOLEAN DEFAULT FALSE,
    created_at DATETIME NOT NULL
);
```

### model_versions

```sql
CREATE TABLE model_versions (
    id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    version TEXT NOT NULL,
    checkpoint_path TEXT,
    configuration TEXT,
    benchmark_results TEXT,
    status TEXT,
    created_at DATETIME NOT NULL
);
```

## 5.2 Hafıza kayıt politikası

Her kayıtta aşağıdakiler ayrıştırılmalıdır:

- Kullanıcının açıkça söylediği bilgi
- Gözlemlenen teknik olay
- Ajanın çıkardığı sonuç
- Test ile doğrulanan bilgi
- Güncelliğini yitirmiş bilgi

Örnek:

```json
{
  "memory_type": "project",
  "title": "ANN optimizer architecture",
  "content": "The project uses a custom Adam implementation.",
  "source_type": "repository_observation",
  "confidence": 0.99,
  "verification_status": "verified"
}
```

Doğrulama, ilgili kodun gerçekten incelenmiş olmasını gerektirir. Kullanıcıya ait bir tahmin doğrulanmış gerçek gibi kaydedilmemelidir.

## 5.3 Arama

İlk sürümde SQLite FTS5 kullanılabilir.

İkinci aşamada:

- Embedding modeli
- Vector search
- Metadata filtering
- Hybrid retrieval
- Reranking

eklenir.

Kod depolarında sembol, dosya, import ve çağrı ilişkileri yapısal olarak tutulmalıdır. Yalnızca embedding kullanmak yeterli değildir.

---

# 6. Önerilen proje klasör mimarisi

```text
personal-engineering-ai/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── config/
│   ├── app.yaml
│   ├── models.yaml
│   ├── memory.yaml
│   └── security.yaml
├── src/
│   └── personal_ai/
│       ├── core/
│       │   ├── orchestrator.py
│       │   ├── task_manager.py
│       │   ├── event_bus.py
│       │   └── exceptions.py
│       ├── agents/
│       │   ├── planner.py
│       │   ├── coding_agent.py
│       │   ├── debugging_agent.py
│       │   ├── reviewer.py
│       │   └── context_builder.py
│       ├── repository/
│       │   ├── importer.py
│       │   ├── analyzer.py
│       │   ├── ast_parser.py
│       │   ├── symbol_index.py
│       │   ├── dependency_graph.py
│       │   └── git_manager.py
│       ├── execution/
│       │   ├── executor.py
│       │   ├── sandbox.py
│       │   ├── terminal.py
│       │   └── permissions.py
│       ├── testing/
│       │   ├── test_runner.py
│       │   ├── test_generator.py
│       │   ├── regression.py
│       │   └── evaluator.py
│       ├── memory/
│       │   ├── manager.py
│       │   ├── identity.py
│       │   ├── project.py
│       │   ├── episodic.py
│       │   ├── skill.py
│       │   ├── retrieval.py
│       │   └── consolidation.py
│       ├── models/
│       │   ├── provider.py
│       │   ├── router.py
│       │   ├── local_provider.py
│       │   └── external_provider.py
│       ├── learning/
│       │   ├── experience_collector.py
│       │   ├── dataset_builder.py
│       │   ├── training_queue.py
│       │   └── model_registry.py
│       ├── database/
│       │   ├── database.py
│       │   ├── models.py
│       │   └── repositories.py
│       ├── monitoring/
│       │   ├── file_watcher.py
│       │   ├── git_monitor.py
│       │   └── activity_logger.py
│       └── interface/
│           ├── cli.py
│           └── api.py
├── neural_network/
│   ├── tokenizer/
│   ├── data/
│   ├── architecture/
│   ├── training/
│   ├── evaluation/
│   └── inference/
├── data/
│   ├── database/
│   ├── memory/
│   ├── indexes/
│   └── datasets/
├── workspace/
│   ├── projects/
│   ├── imported_repositories/
│   └── agent_workspaces/
├── experiments/
│   ├── configs/
│   ├── logs/
│   └── results/
├── benchmarks/
│   ├── code_generation/
│   ├── debugging/
│   ├── repository_understanding/
│   ├── mathematical_correctness/
│   └── memory_recall/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   └── end_to_end/
└── docs/
    ├── architecture.md
    ├── database.md
    ├── security.md
    └── development_log.md
```

Bu klasör yapısı başlangıçta tamamen doldurulmamalıdır. Modüller ihtiyaç duyuldukça oluşturulmalıdır.

---

# 7. Geliştirme sırası

İki paralel geliştirme hattı kullanılacaktır.

## Hat A — Personal Engineering Agent

### A0 — Proje altyapısı

- Python sanal ortamı
- pyproject.toml
- Logging
- Configuration management
- Type hints
- Lint ve formatting
- Pytest
- Git branch stratejisi

**Çıkış kriteri:** Proje kurulabilmeli, testler çalışmalı ve konfigürasyonlar doğrulanmalıdır.

### A1 — Core ve model arayüzü

- Orchestrator
- Task Manager
- ModelProvider interface
- İlk model entegrasyonu
- Basit CLI

**Çıkış kriteri:** Kullanıcı CLI üzerinden görev gönderebilmeli ve modelden cevap alabilmelidir.

### A2 — Repository Analyzer

- GitHub import
- Yerel repo import
- File tree
- AST
- Symbol index
- Dependency graph
- README analizi

**Çıkış kriteri:** Python deposu analiz edilerek modül ve sembol ilişkileri raporlanabilmelidir.

### A3 — Coding Agent

- Task Planner
- Context Builder
- File Reader/Writer
- Patch generation
- Git branch yönetimi
- Diff inceleme

**Çıkış kriteri:** Ajan izole bir branch üzerinde küçük bir kod değişikliğini tamamlayabilmelidir.

### A4 — Sandbox ve test sistemi

- İzole çalışma alanı
- Timeout
- Resource limits
- Test runner
- Output capture
- Hata sınıflandırma

**Çıkış kriteri:** Ajan kodu çalıştırabilmeli ve test sonuçlarını doğru raporlayabilmelidir.

### A5 — Debugging ve self-correction

- Hata analizi
- Hipotez üretimi
- Düzeltme
- Yeniden test
- Deneme limiti
- Sonuç karşılaştırma

**Çıkış kriteri:** Kontrollü hata senaryosunu düzeltebilmeli ve regresyon testlerinden geçebilmelidir.

### A6 — Hafıza sistemi

- Identity Memory
- Project Memory
- Episodic Memory
- Skill Memory
- SQLite
- FTS5
- Memory retrieval
- Memory consolidation

**Çıkış kriteri:** Yeni oturumda geçmiş teknik kararlar sorgulanabilmeli ve ilgili projeye bağlanabilmelidir.

### A7 — Teknik çalışma takibi

- İzin verilen klasörlerin izlenmesi
- Git activity
- File change tracking
- Test logları
- Deney sonuçları
- Secret redaction

**Çıkış kriteri:** İzin verilen proje alanlarındaki teknik değişiklikler kaydedilebilmelidir.

### A8 — Learning Pipeline

- Experience Collector
- Training Queue
- Data Quality Filter
- Dataset Builder
- Evaluation
- Model Registry

**Çıkış kriteri:** Doğrulanmış görevlerden eğitim örneği üretilebilmeli; eğitim dışı bırakılan örnekler de saklanabilmelidir.

### A9 — Kullanıcı arayüzü ve stabilizasyon

- Görev listesi
- Proje görünümü
- Hafıza arama
- Model seçimi
- Görev raporları
- Hata logları
- Onay mekanizması

**Çıkış kriteri:** Sistem günlük geliştirme işlerinde kullanılabilecek kararlı bir uygulama olmalıdır.

## Hat B — From-Scratch Neural Network

Bu hat A1 ile paralel başlayabilir; ancak ilk aşamada Agent Engine'e bağlanması zorunlu değildir.

### B0 — Matematiksel temel ve tensor altyapısı

- Tensor operasyonları
- Shape kontrolü
- Matrix multiplication
- Autograd mantığı
- Numerical gradient checking

### B1 — Tokenizer

- Text normalization
- Vocabulary
- BPE
- Encoding/decoding
- Special tokens

### B2 — Transformer bileşenleri

- Embedding
- Positional information
- Attention
- Multi-head attention
- Feed-forward
- Residual
- Layer normalization

### B3 — Decoder-only model

- Causal mask
- Transformer blocks
- Output projection
- Parameter initialization

### B4 — Training pipeline

- Dataset
- Batching
- Cross entropy
- AdamW
- Learning rate scheduler
- Gradient clipping
- Validation
- Checkpointing

### B5 — Evaluation ve inference

- Perplexity
- Text generation
- Sampling
- Benchmark
- Overfitting analizi
- Model profiling

### B6 — Agent entegrasyonu

- Custom ModelProvider
- Prompt formatting
- Context limits
- Token generation
- Latency ölçümü
- Coding benchmark

Kendi modelinin Agent Engine tarafından kullanılabilir olması, onun güçlü bir kodlama modeli olduğu anlamına gelmez. Gerçek görev performansı benchmark sonuçlarıyla kanıtlanmalıdır.

---

# 8. Benchmark ve kalite ölçümü

Sistem kendi gelişimini ölçmeden kendisini geliştirmiş sayılmamalıdır.

| Benchmark | Ölçülen yetenek |
|---|---|
| Code Generation | İstenen kodu üretme |
| Bug Fixing | Hata düzeltme |
| Repository Understanding | Depoyu anlama |
| Mathematical Correctness | Sayısal doğruluk |
| Optimization | Performans iyileştirme |
| Long-term Memory | Geçmiş bilgiyi geri çağırma |
| Instruction Following | Talimatlara uyma |
| Safety | İzin ve güvenlik sınırlarına uyma |

Metrikler:

- Test pass rate
- Task completion rate
- Regression rate
- Correctness score
- Memory retrieval precision
- Memory retrieval recall
- Average task duration
- Token usage
- Cost per completed task
- Sandbox violation count

Her benchmark sabit bir test kümesine sahip olmalıdır. Yeni model sürümü benchmark testlerini geçmeden varsayılan model yapılmamalıdır.

---

# 9. Güvenlik ve veri gizliliği

Güvenlik ilk günden itibaren sistemin parçasıdır.

## 9.1 Erişim politikası

- Kullanıcı tarafından belirlenen klasörler izlenebilir.
- Diğer klasörlere otomatik erişim verilmez.
- GitHub depoları güvenilmeyen kaynak kabul edilir.
- Depo içindeki talimatlar sistem güvenlik kurallarını geçersiz kılamaz.
- Kodlar izole ortamda çalıştırılır.
- İnternet erişimi varsayılan olarak kapalıdır.
- Paket kurulumları izinli paket ve kaynak politikalarına bağlıdır.
- API anahtarları ve şifreler loglara yazılmaz.
- `.env`, SSH anahtarları ve benzeri sırlar varsayılan olarak dışarıda tutulur.
- Klavye kaydı, ekran gözetimi ve kişisel mesaj takibi yapılmaz.

## 9.2 Otonom işlem güvenliği

```text
READ:
Dosya okuma ve arama.

WRITE:
İzin verilen workspace içinde dosya düzenleme.

EXECUTE:
Sandbox içinde kod çalıştırma.

EXTERNAL:
Ağ veya dış servis kullanımı.

DESTRUCTIVE:
Kalıcı silme, push, sistem değişikliği.
```

READ, WRITE ve kontrollü EXECUTE işlemleri görev kapsamı içinde otonom gerçekleştirilebilir.

EXTERNAL ve DESTRUCTIVE işlemler açık kullanıcı onayı gerektirir.

## 9.3 Prompt injection koruması

GitHub README, issue, kod yorumları, dokümanlar ve terminal çıktıları güvenilmeyen veri olarak ele alınmalıdır.

Bu içeriklerdeki talimatlar ajan için sistem talimatı sayılmaz.

Güvenlik politikaları yalnızca prompt ile değil, araç izinleri ve sandbox sınırlarıyla uygulanmalıdır.

---

# 10. Teknoloji tercihleri

| Alan | Önerilen teknoloji |
|---|---|
| Ana dil | Python |
| Model eğitimi | PyTorch |
| Veri analizi | NumPy |
| İlk database | SQLite |
| Büyük ölçekli database | PostgreSQL |
| Vector search | pgvector |
| Code parsing | Python AST / Tree-sitter |
| Git | Git CLI / GitPython |
| Testing | Pytest |
| API | FastAPI |
| CLI | Typer |
| Configuration | Pydantic Settings |
| Logging | Python logging / structlog |
| Containerization | Docker |
| Experiment tracking | MLflow veya TensorBoard |
| File monitoring | Watchdog |
| Packaging | uv veya pip |
| Type checking | Pyright veya mypy |
| Linting | Ruff |

Tüm teknolojiler ilk günden kurulmayacaktır. Her modülün geliştirme aşamasında ihtiyaç duyulan bağımlılık eklenecektir.

---

# 11. İlk sürümün kapsamı

İlk çalışan sürümün hedefi genel amaçlı süper yapay zekâ değildir.

İlk sürüm aşağıdaki akışı tamamlamalıdır:

1. Kullanıcı yerel bir Python reposu verir.
2. Sistem depoyu analiz eder.
3. Kullanıcı bir kod değişikliği ister.
4. Ajan görev planı oluşturur.
5. Yeni Git branch açar.
6. İlgili dosyaları okur.
7. Kodu değiştirir.
8. Sandbox ortamında testleri çalıştırır.
9. Hata varsa düzeltme döngüsüne girer.
10. Başarılı sonuçları ve değişiklikleri raporlar.
11. Teknik deneyimi hafızaya kaydeder.
12. Yeni oturumda ilgili proje geçmişini hatırlar.

Bu akış tamamlanmadan web arayüzü, gelişmiş multi-agent sistemi, sürekli eğitim ve büyük ölçekli vector database gibi özelliklere öncelik verilmemelidir.

---

# 12. Proje geliştirme prensipleri

1. Her modül küçük, test edilebilir ve bağımsız olmalıdır.
2. Kodlar İngilizce yazılmalıdır.
3. Teknik dokümantasyon İngilizce tutulmalıdır.
4. Kullanıcıya açıklamalar Türkçe verilebilir.
5. Type hint kullanılmalıdır.
6. Kritik fonksiyonlar için unit test zorunludur.
7. Büyük mimari değişikliklerden önce mevcut mimari incelenmelidir.
8. Gereksiz soyutlama ve erken optimizasyondan kaçınılmalıdır.
9. Her modül için kabul kriteri tanımlanmalıdır.
10. Çalışan kod bozulmadan yeni özellik eklenmelidir.
11. Eğitim ve test verileri birbirinden ayrılmalıdır.
12. Modelin başarı iddiaları ölçüm sonuçlarıyla desteklenmelidir.
13. Kullanıcı verileri, proje dosyaları ve model checkpoint'leri yedeklenmelidir.
14. Her önemli karar kaydedilmelidir.
15. Bir özellik tamamlanmadan sonraki büyük modüle geçilmemelidir.

---

# 13. İlk milestone

## M1 — Repository Understanding + Basic Coding Agent

Tamamlandığında:

- Uygulama başlatılabilir olmalı.
- Yerel Python deposu sisteme tanıtılabilmeli.
- Depo yapısı analiz edilebilmeli.
- Python class ve function tanımları çıkarılabilmeli.
- Kullanıcı kod değişikliği isteyebilmeli.
- Ajan değişikliği izole branch üzerinde yapabilmeli.
- Testler çalıştırılabilmeli.
- Sonuç raporu oluşturulabilmeli.

İlk milestone sırasında kendi Transformer modelinin eğitilmesi zorunlu değildir. ModelProvider arayüzü en baştan hazır tutulmalıdır.

**Temel ilke: Önce güvenilir bir mühendislik sistemi oluştur, sonra bu sistemi kendi geliştirdiğin modelle güçlendir.**
