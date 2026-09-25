# Amazon ML Challenge - Entity Resolution Methodology

## 1. Methodology Used
Our approach uses a two-stage ML pipeline to solve the entity resolution task at scale:
1. **Candidate Generation (Blocking)**: Due to the massive dataset size (2M+ Source 1 records and 10M+ Source 2/3 records), we employ a fast blocking strategy to drastically reduce the search space and generate plausible candidate pairs.
2. **Pairwise Classification (Matching)**: We extract robust string similarity features (Jaro-Winkler, Levenshtein, Jaccard) on the generated candidate pairs and train an **XGBoost Classifier** to predict whether the pair is a true match or a false positive. We threshold the probabilities at 0.5 to maximize the F_0.5 score which heavily penalizes false merges.

## 2. Candidate Generation/Blocking Strategy
We use a union of two fast heuristic blocking strategies to maintain high recall while reducing the candidate pairs to a manageable amount:
- **First Token Blocking**: We extract the first alphabetic token (>= 3 characters) from the normalized business name. S1 records are blocked against S2/S3 records sharing the exact same first token. To prevent "explosion" of candidates from generic tokens (e.g., "The", "Sri"), we filter out tokens that appear in more than 2,000 records.
- **Exact Name Blocking**: We also pair records that have an exact match on their fully normalized business name string to ensure we don't miss obvious matches that might have failed the token frequency filter.

Candidates generated per entity are capped at a reasonable limit (20) to ensure the inference time remains low and scalable.

## 3. Model Architecture and Feature Engineering
### Feature Engineering
We normalize strings by lowercasing, removing punctuation, and resolving common abbreviations (e.g., `corp` -> `corporation`, `rd` -> `road`). Then, for each candidate pair, we extract 9 features:
- **Name Features**: Length difference, Levenshtein similarity, Jaro-Winkler similarity, Token Jaccard similarity, and Exact Match boolean.
- **Address Features**: Levenshtein similarity, Jaro-Winkler similarity, Token Jaccard similarity, and Exact Match boolean.
*RapidFuzz* is used for highly optimized string distance calculations.

### Model Architecture
- **Model**: XGBoost Classifier (tree-based algorithm).
- **Hyperparameters**: `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`.
- **Training Strategy**: We construct a balanced training dataset by sampling 20,000 entities from S1, generating their candidates via blocking, assigning positive labels based on ground truth, and down-sampling the negative candidates to maintain a reasonable class balance (1:5 positive-to-negative ratio). The model is validated on a 20% holdout split.

## 4. Any other relevant information about the approach
- **Thresholding**: We use a default prediction threshold of `0.5`. Since the F_0.5 metric weights precision twice as much as recall, this high threshold ensures we do not output false matches lightly. Singletons (S1 entities with no candidates scoring > 0.5) are automatically preserved.
- **Constraints**: The XGBoost model contains significantly fewer than 8 Billion parameters and uses the appropriate open-source licenses, adhering to all challenge constraints. No external data sources or APIs were used.
