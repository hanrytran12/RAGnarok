# Vietnamese-English QASPER Translation Review Queue

> [!IMPORTANT]
> Automated integrity checks verify structural linkage, numerals, acronyms, polarity cues, and question types.
> **Automated audit NEVER marks a translation as human-verified.** Only explicit human reviewer decisions applied via `--apply-decisions` may promote items out of `PENDING_HUMAN_REVIEW`.

## Summary

- **Dataset:** `qasper_vi_en_crosslingual_eval` (`data/qasper/splits/test.json`)
- **Total questions:** 35
- **Errors:** 0
- **Warnings:** 2
- **Informational terminology notices:** 1
- **PENDING_HUMAN_REVIEW:** 35
- **APPROVED_BY_HUMAN:** 0
- **CORRECTION_REQUIRED:** 0
- **REJECTED_BY_HUMAN:** 0

## How to Record Human Review Decisions

Create a JSON decisions file matching:
```json
{
  "reviewer": "Your Name",
  "reviewed_at": "2026-12-10",
  "decisions": [
    {
      "question_id": "52868394eb2b3b37eb5f47f51c06ad53061f4495",
      "status": "APPROVED_BY_HUMAN",
      "corrected_question_vi": null,
      "notes": "Accurate translation preserving dataset terminology"
    }
  ]
}
```
Then apply decisions with:
```powershell
.\.venv\Scripts\python.exe scripts/audit_vi_dataset.py --apply-decisions path\to\decisions.json
```

## Review Queue

### 1. `52868394eb2b3b37eb5f47f51c06ad53061f4495` (Paper `2002.06854`)

- **Paper Title:** HotelRec: a Novel Very Large-Scale Hotel Recommendation Dataset
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** How did they obtain the dataset?
- **Existing Vietnamese Question:** Họ đã thu thập bộ dữ liệu bằng cách nào?
- **Expected Answer Preview:** The authors crawled all areas listed an TripAdvisor's SiteIndex and gathered all links related to hotels. Using Selenium, they put a time gap between opening each page, to mimic hu
- **Relevant Evidence Reference (9 spans):** We first crawled all areas listed on TripAdvisor's SiteIndex. Each area link leads to another page containing different information, such as a list of accommodations, or restaurants; we gathered all links corresponding t
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 2. `713e1c7b0ab17759ba85d7cd2041e387831661df` (Paper `2002.06854`)

- **Paper Title:** HotelRec: a Novel Very Large-Scale Hotel Recommendation Dataset
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Did they experiment on this dataset?
- **Existing Vietnamese Question:** Họ có tiến hành thực nghiệm trên bộ dữ liệu này không?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (4 spans):** In contrast, we propose in this work HotelRec, a novel large-scale hotel recommendation dataset based on hotel reviews from TripAdvisor, and containing approximately 50 million reviews. A sample review is shown in Figure
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 3. `91e361e85c6d3884694f3c747d61bfcef171bab0` (Paper `1909.12079`)

- **Paper Title:** Improving Fine-grained Entity Typing with Entity Linking
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** How do they obtain the entity linking results in their model?
- **Existing Vietnamese Question:** Họ thu được kết quả entity linking trong mô hình của mình như thế nào?
- **Expected Answer Preview:** They use an EL algorithm that links the mention to the entity with the help of the greatest commonness score.
- **Relevant Evidence Reference (6 spans):** Given a piece of text and the span of an entity mention in this text, fine-grained entity typing (FET) is the task of assigning fine-grained type labels to the mention BIBREF0. The assigned labels should be context depen
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 4. `6295951fda0cfa2eb4259d544b00bc7dade7c01e` (Paper `1909.12079`)

- **Paper Title:** Improving Fine-grained Entity Typing with Entity Linking
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Which model architecture do they use?
- **Existing Vietnamese Question:** Họ sử dụng kiến trúc mô hình nào?
- **Expected Answer Preview:** BiLSTMs MLP
- **Relevant Evidence Reference (7 spans):** Our FET approach is illustrated in Figure FIGREF4. It first constructs three representations: context representation, mention string representation, and KB type representation. Note that the KB type representation is obt
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 5. `3f717e6eceab0a066af65ddf782c1ebc502c28c0` (Paper `1909.12079`)

- **Paper Title:** Improving Fine-grained Entity Typing with Entity Linking
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Which datasets do they evaluate on?
- **Existing Vietnamese Question:** Họ đánh giá trên những bộ dữ liệu nào?
- **Expected Answer Preview:** FIGER (GOLD) BIBREF0 BBN BIBREF5
- **Relevant Evidence Reference (2 spans):** We use two datasets: FIGER (GOLD) BIBREF0 and BBN BIBREF5. The sizes of their tag sets are 113 and 47, respectively. FIGER (GOLD) allows mentions to have multiple type paths, but BBN does not. Another commonly used datas
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 6. `6e040e80f2da69d50386a90a38ed6d2fa4f77bbd` (Paper `1911.04474`)

- **Paper Title:** TENER: Adapting Transformer Encoder for Named Entity Recognition
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Which NER dataset do they use?
- **Existing Vietnamese Question:** Họ sử dụng bộ dữ liệu NER nào?
- **Expected Answer Preview:** CoNLL2003 OntoNotes 5.0 OntoNotes 4.0. Chinese NER dataset MSRA Weibo NER Resume NER
- **Relevant Evidence Reference (11 spans):** We evaluate our model in two English NER datasets and four Chinese NER datasets.
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 7. `aebd1f0d728d0de5f76238844da044a44109f76f` (Paper `1911.04474`)

- **Paper Title:** TENER: Adapting Transformer Encoder for Named Entity Recognition
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** How do they incorporate direction and relative distance in attention?
- **Existing Vietnamese Question:** Họ tích hợp thông tin hướng và khoảng cách tương đối vào cơ chế attention bằng cách nào?
- **Expected Answer Preview:** by using an relative sinusodial positional embedding and unscaled attention
- **Relevant Evidence Reference (14 spans):** Therefore, to improve the Transformer with direction- and distance-aware characteristic, we calculate the attention scores using the equations below:
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 8. `cb4086ad022197da79f28dc609d0de90108c4543` (Paper `1911.04474`)

- **Paper Title:** TENER: Adapting Transformer Encoder for Named Entity Recognition
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Do they outperform current NER state-of-the-art models?
- **Existing Vietnamese Question:** Họ có vượt qua các mô hình NER tiên tiến nhất hiện tại không?
- **Expected Answer Preview:** No
- **Relevant Evidence Reference (19 spans):** Experiment ::: Data
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 9. `acac0606aab83cae5d13047863c7af542d58e54c` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** is this the first dataset with a grading scaling rather than binary?
- **Existing Vietnamese Question:** Đây có phải là bộ dữ liệu đầu tiên sử dụng thang điểm phân cấp thay vì nhãn nhị phân không?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (2 spans):** To estimate the level of controversy associated with a Wikipedia concept, we propose to simply examine the words in the sentences in which the concept is referenced. Because a concept can often be found in multiple conte
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 10. `2ee4ecf98ef7d02c9e4d103968098fe35f067bbb` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** what are the existing datasets for this task?
- **Existing Vietnamese Question:** Những bộ dữ liệu hiện có cho bài toán này là gì?
- **Expected Answer Preview:** 480 concepts previously analyzed in BIBREF1, BIBREF4
- **Relevant Evidence Reference (6 spans):** Dataset I consists of 480 concepts previously analyzed in BIBREF1, BIBREF4. 240 are positive examples, titles from the Wikipedia list of controversial issues, and 240 are negative examples chosen at random and exclusive 
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 11. `82f8843b59668567bba09fc8f93963ca7d1fe107` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** what is the size of the introduced dataset?
- **Existing Vietnamese Question:** Kích thước của bộ dữ liệu mới được giới thiệu là bao nhiêu?
- **Expected Answer Preview:** 608 controversial Wikipedia concepts 3561 concepts
- **Relevant Evidence Reference (8 spans):** We consider three datasets, two of which are a contribution of this work.
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 12. `376e8ed6e039e07c892c77b7525778178d56acb7` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** did they crowdsource annotations?
- **Existing Vietnamese Question:** Họ có thuê cộng đồng gán nhãn dữ liệu (crowdsourcing) không?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (3 spans):** Dataset III is extracted from 3561 concepts whose Wikipedia pages are under edit protection, assuming that many of them are likely to be controversial. They were then crowd-annotated, with 10 or more annotators per conce
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 13. `4de6bcddd46726bf58326304b0490fdb9e7e86ec` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** how was labeling done?
- **Existing Vietnamese Question:** Quy trình gán nhãn được thực hiện như thế nào?
- **Expected Answer Preview:** The annotation instructions were: “Given a topic and its description on Wikipedia, mark if this is a topic that people are likely to argue about.”. After that, annotations were nor
- **Relevant Evidence Reference (6 spans):** Dataset III is extracted from 3561 concepts whose Wikipedia pages are under edit protection, assuming that many of them are likely to be controversial. They were then crowd-annotated, with 10 or more annotators per conce
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 14. `e831ce6c406bf5d1c493162732e1b320abb71b6f` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** where does their dataset come from?
- **Existing Vietnamese Question:** Bộ dữ liệu của họ có nguồn gốc từ đâu?
- **Expected Answer Preview:** Wikipedia list of controversial issues concepts whose Wikipedia pages are under edit protection
- **Relevant Evidence Reference (7 spans):** Dataset II is based on a more recent version of the Wikipedia list of controversial issues (May 2017). As positive examples we take, from this list, all concepts which appear more than 50 times in Wikipedia. This leaves 
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 15. `634a071b13eb7139e77872ecfdc135a2eb2f89da` (Paper `1908.07491`)

- **Paper Title:** Controversy in Context
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** what are the baselines?
- **Existing Vietnamese Question:** Các phương pháp cơ sở (baselines) là gì?
- **Expected Answer Preview:** Nearest neighbors (NN) Estimator Naive Bayes (NB) Estimator Recurrent neural network (RNN)
- **Relevant Evidence Reference (9 spans):** Nearest neighbors (NN) Estimator: We used the pre-trained GloVe embeddings BIBREF11 of concepts to implement a nearest-neighbor estimator as follows. Given a concept $c$, we extract all labeled concepts within a given ra
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 16. `4dc4180127761e987c1043d5f8b94512bbe74d4f` (Paper `1603.09405`)

- **Paper Title:** Enhancing Sentence Relation Modeling with Auxiliary Character-level Embedding
- **Answer Type:** `abstractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** By how much do they outperform existing methods?
- **Existing Vietnamese Question:** Họ vượt trội hơn các phương pháp hiện có bao nhiêu?
- **Expected Answer Preview:** In Semantic Relatedness task their model outperforms existing methods by more than 0.023 Pearson Correlation. In Textual Entailment task their model scores 0.004 accuracy lesser th
- **Relevant Evidence Reference (5 spans):** FLOAT SELECTED: Table 1: Semantic Relatedness Task Comparison.
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 17. `420862798054f736128a6f0c4393c7f9cc648b40` (Paper `1603.09405`)

- **Paper Title:** Enhancing Sentence Relation Modeling with Auxiliary Character-level Embedding
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Which datasets do they evaluate on?
- **Existing Vietnamese Question:** Họ đánh giá trên các bộ dữ liệu nào?
- **Expected Answer Preview:** SICK (Sentences Involving Compositional Knowledge) dataset
- **Relevant Evidence Reference (2 spans):** We selected two related sentence relation modeling tasks: semantic relatedness task, which measures the degree of semantic relatedness of a sentence pair by assigning a relatedness score ranging from 1 (completely unrela
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 18. `ad8411edf11d3429c9bdd08b3e07ee671464d73c` (Paper `1603.09405`)

- **Paper Title:** Enhancing Sentence Relation Modeling with Auxiliary Character-level Embedding
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Do they separately evaluate performance of their learned representations (before forwarding them to the CNN layer)?
- **Existing Vietnamese Question:** Họ có đánh giá riêng hiệu năng của các biểu diễn đã học trước khi đưa qua tầng CNN không?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (2 spans):** Table TABREF35 show the comparisons between tree and sequential based methods. We can see that, if we don't deploy CNN, simple Tree LSTM yields better result than traditional LSTM, but worse than Bidirectional LSTM. This
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 19. `041529e15b70b21986adb781fd9b94b595e451ed` (Paper `1602.04341`)

- **Paper Title:** Attention-Based Convolutional Neural Network for Machine Comprehension
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** what was the margin their system outperformed previous ones?
- **Existing Vietnamese Question:** Hệ thống của họ vượt trội hơn các hệ thống trước đó với mức chênh lệch bao nhiêu?
- **Expected Answer Preview:** 15.6/16.5 (accuracy/NDCG) on MCTest-150 and 7.3/4.6 on MCTest-500
- **Relevant Evidence Reference (19 spans):** Concretely, we propose HABCNN, a hierarchical attention-based convolutional neural network, to address this task in two roadmaps. In the first one, we project the document in two different ways, one based on question-att
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 20. `da2350395867b5fd4dbf968b5a1cd6921ab6dd37` (Paper `1602.04341`)

- **Paper Title:** Attention-Based Convolutional Neural Network for Machine Comprehension
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** what prior approaches did they compare to?
- **Existing Vietnamese Question:** Họ đã so sánh với những hướng tiếp cận trước đó nào?
- **Expected Answer Preview:** Addition Addition-proj Neural Reasoner Attentive Reader
- **Relevant Evidence Reference (14 spans):** This work focuses on the comparison with systems about distributed representation learning and deep learning:
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 21. `89414ef7fcb2709c47827f30a556f543b9a9e6e0` (Paper `1908.08917`)

- **Paper Title:** A Lost Croatian Cybernetic Machine Translation Program
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** How does this research compare to research going on in the US and USSR at this time?
- **Existing Vietnamese Question:** Nghiên cứu này so sánh thế nào với các nghiên cứu diễn ra ở Mỹ và Liên Xô vào thời điểm đó?
- **Expected Answer Preview:** lagging only a couple of years behind the research of the superpowers
- **Relevant Evidence Reference (12 spans):** Laszlo and Petrović BIBREF11 also commented on the state of the art of the time, noting the USA prototype efforts from 1954 and the publication of a collection of research papers in 1955 as well as the USSR efforts start
- **Automatically Identified Concerns:** INFO: English uppercase/technical tokens not verbatim in question_vi: ['US', 'USSR'] (verify translated vs omitted terminology).
- **Suggested Correction:** None

### 22. `faffcc6ef27c1441e6528f924e320368430d8da3` (Paper `1908.08917`)

- **Paper Title:** A Lost Croatian Cybernetic Machine Translation Program
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What is the reason this research was not adopted in the 1960s?
- **Existing Vietnamese Question:** Lý do nghiên cứu này không được áp dụng rộng rãi vào thập niên 1960 là gì?
- **Expected Answer Preview:** the lack of funding
- **Relevant Evidence Reference (8 spans):** In the USSR, there were four major approaches to machine translation in the late 1950s BIBREF7. The first one was the research at the Institute for Precise Mechanics and Computational Technology of the USSR Academy of Sc
- **Automatically Identified Concerns:** WARNING: Polarity check: English question contains negation cue, but Vietnamese body appears affirmative.
- **Suggested Correction:** None

### 23. `afad388a0141bdda5ca9586803ac53d5f10f41f6` (Paper `1908.08917`)

- **Paper Title:** A Lost Croatian Cybernetic Machine Translation Program
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What is included in the cybernetic methods mentioned?
- **Existing Vietnamese Question:** Các phương pháp điều khiển học được nhắc đến bao gồm những gì?
- **Expected Answer Preview:** compile a dictionary of words sorted from the end of the word to the beginning make a word frequency table create a good thesaurus
- **Relevant Evidence Reference (8 spans):** Finka and Laszlo envisioned three main data preparation tasks that are needed before prototype development could commence BIBREF10. The first task is to compile a dictionary of words sorted from the end of the word to th
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 24. `baaa6ad7148b785429a20f38786cd03ab9a2646e` (Paper `1908.08917`)

- **Paper Title:** A Lost Croatian Cybernetic Machine Translation Program
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What were the usual logical approaches of the time period?
- **Existing Vietnamese Question:** Những hướng tiếp cận logic phổ biến trong giai đoạn đó là gì?
- **Expected Answer Preview:** They evaluated the majority of algorithms known at the time algorithms over meticulously prepared datasets, whose main strength was data cleaning, and by 1959 they have built a Ger
- **Relevant Evidence Reference (5 spans):** In the USSR, there were four major approaches to machine translation in the late 1950s BIBREF7. The first one was the research at the Institute for Precise Mechanics and Computational Technology of the USSR Academy of Sc
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 25. `bc05503eef25c732f1785e29d59b6022f12ba094` (Paper `1903.10318`)

- **Paper Title:** Fine-tune BERT for Extractive Summarization
- **Answer Type:** `abstractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What other evaluation metrics did they use other than ROUGE-L??
- **Existing Vietnamese Question:** Ngoài ROUGE-L, họ còn sử dụng những độ đo đánh giá nào khác?
- **Expected Answer Preview:** they also use ROUGE-1 and ROUGE-2
- **Relevant Evidence Reference (2 spans):** FLOAT SELECTED: Table 1: Test set results on the CNN/DailyMail dataset using ROUGE F1. Results with ∗ mark are taken from the corresponding papers.
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 26. `a6603305f4fd3dd0010ac31243c40999a116537e` (Paper `1903.10318`)

- **Paper Title:** Fine-tune BERT for Extractive Summarization
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Do they encode sentences separately or together?
- **Existing Vietnamese Question:** Họ mã hóa từng câu riêng lẻ hay mã hóa gộp cùng nhau?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (3 spans):** As illustrated in Figure 1, we insert a [CLS] token before each sentence and a [SEP] token after each sentence. In vanilla BERT, The [CLS] is used as a symbol to aggregate features from one sentence or a pair of sentence
- **Automatically Identified Concerns:** WARNING: Question-type mismatch: English yes/no question lacks Vietnamese boolean framing ('có ... không?').
- **Suggested Correction:** None

### 27. `2ba4477d597b1fd123d14be07a7780ccb5c4819b` (Paper `1903.10318`)

- **Paper Title:** Fine-tune BERT for Extractive Summarization
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** How do they use BERT to encode the whole text?
- **Existing Vietnamese Question:** Họ dùng BERT để mã hóa toàn bộ văn bản bằng cách nào?
- **Expected Answer Preview:** insert a [CLS] token before each sentence and a [SEP] token after each sentence use interval segment embeddings to distinguish multiple sentences within a document
- **Relevant Evidence Reference (7 spans):** As illustrated in Figure 1, we insert a [CLS] token before each sentence and a [SEP] token after each sentence. In vanilla BERT, The [CLS] is used as a symbol to aggregate features from one sentence or a pair of sentence
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 28. `027814f3a879a6c7852e033f9d99519b8729e444` (Paper `1903.10318`)

- **Paper Title:** Fine-tune BERT for Extractive Summarization
- **Answer Type:** `abstractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What is the ROUGE-L score of baseline method?
- **Existing Vietnamese Question:** Điểm ROUGE-L của phương pháp cơ sở (baseline) là bao nhiêu?
- **Expected Answer Preview:** 37.17 for the baseline model using a non-pretrained Transformer
- **Relevant Evidence Reference (1 spans):** FLOAT SELECTED: Table 1: Test set results on the CNN/DailyMail dataset using ROUGE F1. Results with ∗ mark are taken from the corresponding papers.
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 29. `00df1ff914956d4d23299d02fd44e4c985bb61fa` (Paper `1903.10318`)

- **Paper Title:** Fine-tune BERT for Extractive Summarization
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Which is the baseline method?
- **Existing Vietnamese Question:** Phương pháp cơ sở (baseline) là phương pháp nào?
- **Expected Answer Preview:** non-pretrained Transformer baseline
- **Relevant Evidence Reference (2 spans):** The experimental results on CNN/Dailymail datasets are shown in Table 1. For comparison, we implement a non-pretrained Transformer baseline which uses the same architecture as BERT, but with smaller parameters. It is ran
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 30. `3d662fb442d5fc332194770aac835f401c2148d9` (Paper `1911.09247`)

- **Paper Title:** How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Do they report results only on English data?
- **Existing Vietnamese Question:** Họ có chỉ báo cáo kết quả trên dữ liệu tiếng Anh không?
- **Expected Answer Preview:** No
- **Relevant Evidence Reference (8 spans):** We use 303 sub areas from Stack Exchange data dumps. The full list of area names is in the appendix. We do not include Stack Overflow because it is too specific to programming related questions. We also exclude all quest
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 31. `2280ed1e2b3e99921e2bca21231af43b58ca04f0` (Paper `1911.09247`)

- **Paper Title:** How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What is the baseline method?
- **Existing Vietnamese Question:** Phương pháp cơ sở (baseline) là gì?
- **Expected Answer Preview:** evaluate the original ill-formed question using the automatic metrics
- **Relevant Evidence Reference (2 spans):** To evaluate model performance, we apply our trained models to rewrite the ill-formed questions in TEST and treat the well-formed question in each pair as the reference sentence. We then compute BLEU-4 BIBREF28, ROUGE-1, 
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 32. `961a97149127e1123c94fbf7e2021eb1aa580ecb` (Paper `1911.09247`)

- **Paper Title:** How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What aspects are used to judge question quality?
- **Existing Vietnamese Question:** Những khía cạnh nào được dùng để đánh giá chất lượng câu hỏi?
- **Expected Answer Preview:** Is the question grammatically correct? Is the spelling correct? Is the question an explicit question, rather than a search query, a command, or a statement?
- **Relevant Evidence Reference (7 spans):** To understand the quality of the question rewriting examples in the MQR dataset, we ask human annotators to judge the quality of the questions in the DEV and TEST splits (abbreviated as DEVTEST onward). Specifically, we 
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 33. `1e4f45c956dfb40fadb8e10d4c1bfafa8968be4d` (Paper `1911.09247`)

- **Paper Title:** How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What did the human annotations consist of?
- **Existing Vietnamese Question:** Phần gán nhãn của con người bao gồm những gì?
- **Expected Answer Preview:** Is the question grammatically correct? Is the spelling correct? Is the question an explicit question annotators were asked to annotate each aspect with a binary (0/1) answer
- **Relevant Evidence Reference (7 spans):** To understand the quality of the question rewriting examples in the MQR dataset, we ask human annotators to judge the quality of the questions in the DEV and TEST splits (abbreviated as DEVTEST onward). Specifically, we 
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 34. `627ce8a1db08a732d5a8f7e1f8a72e3de89847e6` (Paper `1911.09247`)

- **Paper Title:** How to Ask Better Questions? A Large-Scale Multi-Domain Dataset for Rewriting Ill-Formed Questions
- **Answer Type:** `extractive`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** What characterizes the 303 domains? e.g. is this different subject tags?
- **Existing Vietnamese Question:** Điều gì đặc trưng cho 303 lĩnh vực (domains), ví dụ đây có phải các thẻ chủ đề khác nhau không?
- **Expected Answer Preview:** sub areas from Stack Exchange data dumps
- **Relevant Evidence Reference (3 spans):** We use 303 sub areas from Stack Exchange data dumps. The full list of area names is in the appendix. We do not include Stack Overflow because it is too specific to programming related questions. We also exclude all quest
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None

### 35. `5ae005917efc17a505ba1ba5e996c4266d6c74b6` (Paper `1806.06571`)

- **Paper Title:** SubGram: Extending Skip-gram Word Representation with Substrings
- **Answer Type:** `boolean`
- **Human Review Status:** `PENDING_HUMAN_REVIEW`
- **Dataset Verification Label:** `ai_authored_pending_human_review`
- **Original English Question:** Did they use the same dataset as Skip-gram to train?
- **Existing Vietnamese Question:** Họ có dùng cùng bộ dữ liệu với Skip-gram để huấn luyện không?
- **Expected Answer Preview:** Yes
- **Relevant Evidence Reference (8 spans):** We train our NN on words and their contexts extracted from the English wikipedia dump from May 2015. We have cleaned the data by replacing all numbers with 0 and removing special characters except those usually present i
- **Automatically Identified Concerns:** None
- **Suggested Correction:** None
