# M5.4 Error Analysis - Day 5

**Goal:** Analyse 20 failures from the best model (fine-tuned + filters) on the three test sets.
Identify top 3 error causes with example images.

---

## Methodology

1. Run best model (fine-tuned CLIP + hybrid filters) on all three test sets
2. Collect queries where the correct product is **not in top 10** (Recall@10 = 0)
3. Select 20 diverse failures across test sets
4. Categorise each failure
5. Write top 3 causes with examples

---

## Test Set Coverage

| Test Set | Total Queries | Failures to Collect |
|----------|---------------|---------------------|
| Auto (captions) | 4,445 | ~8 |
| Human | 100 | ~8 |
| Image | 50 | ~4 |
| **Total** | **4,595** | **20** |

---

## Failure Categories

| Category | Description | Example Query |
|----------|-------------|---------------|
| **Colour Confusion** | Model retrieves wrong colour despite colour in query | "red dress" → returns blue dresses |
| **Rare Category** | Article type has < 50 products in catalogue | "saree", "lehenga", "cufflinks" |
| **Vague/Ambiguous Query** | Query lacks specific attributes | "something for her feet", "cool summer outfit" |
| **Gender Mismatch** | Model ignores gender in query | "men's shirt" → returns women's shirts |
| **Season/Usage Ignored** | Model retrieves wrong season/occasion | "winter jacket" → returns summer jackets |
| **Attribute Conflict** | Query has conflicting attributes | "black white shirt" |
| **Synonym/Paraphrase Gap** | Query uses words not in metadata vocab | "tee" vs "t-shirt", "sneakers" vs "sports shoes" |
| **Image Query Mismatch** | Photo query retrieves visually similar but wrong category | Photo of red sneaker → returns red flats |

---

## Failure Log (Fill in 20 entries)

| # | Test Set | Query ID | Query Text | Predicted Top 1 | Ground Truth | Category | Notes |
|---|----------|----------|------------|-----------------|--------------|----------|-------|
| 1 | | | | | | | |
| 2 | | | | | | | |
| 3 | | | | | | | |
| 4 | | | | | | | |
| 5 | | | | | | | |
| 6 | | | | | | | |
| 7 | | | | | | | |
| 8 | | | | | | | |
| 9 | | | | | | | |
| 10 | | | | | | | |
| 11 | | | | | | | |
| 12 | | | | | | | |
| 13 | | | | | | | |
| 14 | | | | | | | |
| 15 | | | | | | | |
| 16 | | | | | | | |
| 17 | | | | | | | |
| 18 | | | | | | | |
| 19 | | | | | | | |
| 20 | | | | | | | |

---

## Top 3 Error Causes (Fill after analysis)

### 1. [Cause Name] — X% of failures (N/20)

**Description:**

**Example Failures:**
- Query: "" → Predicted: "" vs Truth: ""
- Query: "" → Predicted: "" vs Truth: ""

**Root Cause:**

**Potential Fix:**

---

### 2. [Cause Name] — X% of failures (N/20)

**Description:**

**Example Failures:**
- Query: "" → Predicted: "" vs Truth: ""
- Query: "" → Predicted: "" vs Truth: ""

**Root Cause:**

**Potential Fix:**

---

### 3. [Cause Name] — X% of failures (N/20)

**Description:**

**Example Failures:**
- Query: "" → Predicted: "" vs Truth: ""
- Query: "" → Predicted: "" vs Truth: ""

**Root Cause:**

**Potential Fix:**

---

## Other Notable Causes

| Cause | Count | Example |
|-------|-------|---------|
| | | |

---

## Comparison: Pretrained vs Fine-tuned vs Fine-tuned + Filters

| Metric | Pretrained | Fine-tuned | FT + Filters | Best Failure Reduction |
|--------|------------|------------|--------------|------------------------|
| Recall@10 (Human) | | | | |
| Recall@10 (Image) | | | | |
| Recall@10 (Auto) | | | | |
| Top Failure Category | | | | |

*Fill after M5.3 comparison run.*