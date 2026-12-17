# Day 5 — M5.4 Detailed Error Analysis

## 1. Evaluation Information

- **Test set:** Human evaluation set
- **Retrieval method:** Fine-tuned CLIP
- **Analysis metric:** Recall@10
- **Attribute rule:** attribute

## 2. Overall Performance

| Metric | Result |
|---|---:|
| Total queries | 100 |
| Successful queries | 92 |
| Complete misses | 8 |
| Success rate | 92.00% |
| Failure rate | 8.00% |
| Recall@5 | 0.8900 |
| Recall@10 | 0.9200 |
| MRR | 0.7147 |
| nDCG@10 | 0.5466 |

## 3. Attribute Mismatch Statistics

Each attribute is analysed independently. A single failed query can contribute to multiple attribute mismatch counts.

| Attribute | Mismatch Count | Percentage of Failures |
|---|---:|---:|
| gender | 3 | 37.50% |
| masterCategory | 0 | 0.00% |
| subCategory | 0 | 0.00% |
| articleType | 1 | 12.50% |
| baseColour | 1 | 12.50% |
| season | 0 | 0.00% |
| usage | 0 | 0.00% |

## 4. Primary Failure Categories

Each failed query is assigned one primary diagnostic category using the priority rules in this analysis.

| Failure Category | Count | Percentage |
|---|---:|---:|
| No identified attribute mismatch | 3 | 37.50% |
| Gender mismatch | 3 | 37.50% |
| Category mismatch | 1 | 12.50% |
| Colour mismatch | 1 | 12.50% |

## 5. Detailed Failed Query Analysis

### Failure 1

- **Original query:** blue sandals for women
- **Query word count:** 4
- **Primary category:** No identified attribute mismatch

**Expected attributes:**

- gender: women, unisex
- articleType: sandals
- baseColour: blue, navy blue, turquoise blue

**Detected attribute mismatches:**

- No explicit attribute mismatch detected.

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 53138 | Heels | Blue | Women | Winter | Casual |
| 2 | 14384 | Heels | Blue | Women | Winter | Casual |
| 3 | 6342 | Heels | Blue | Women | Winter | Casual |
| 4 | 14477 | Heels | Blue | Women | Summer | Casual |
| 5 | 2879 | Heels | Blue | Women | Winter | Casual |
| 6 | 36615 | Heels | Blue | Women | Winter | Casual |
| 7 | 43006 | Sandals | Black | Men | Fall | Casual |
| 8 | 56935 | Heels | Blue | Women | Winter | Casual |
| 9 | 17003 | Flats | Blue | Women | Winter | Casual |
| 10 | 55648 | Flats | Blue | Women | Winter | Casual |


### Failure 2

- **Original query:** girls pink top
- **Query word count:** 3
- **Primary category:** Gender mismatch

**Expected attributes:**

- gender: girls
- articleType: tops
- baseColour: pink, rose

**Detected attribute mismatches:**

- **gender:** expected girls; retrieved unisex, women

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 52097 | Tops | Pink | Women | Summer | Casual |
| 2 | 2280 | Tshirts | Pink | Women | Fall | Sports |
| 3 | 45946 | Tshirts | White | Women | Summer | Casual |
| 4 | 41388 | Shirts | Pink | Women | Summer | Casual |
| 5 | 16534 | Tops | Pink | Women | Fall | Casual |
| 6 | 2293 | Tshirts | Pink | Women | Fall | Casual |
| 7 | 22391 | Tshirts | Pink | Unisex | Fall | Casual |
| 8 | 44699 | Tops | Pink | Women | Summer | Casual |
| 9 | 41777 | Tops | Pink | Women | Summer | Casual |
| 10 | 25923 | Tshirts | Pink | Women | Summer | Casual |


### Failure 3

- **Original query:** boys blue shirt
- **Query word count:** 3
- **Primary category:** Gender mismatch

**Expected attributes:**

- gender: boys
- articleType: shirts
- baseColour: blue, navy blue, turquoise blue

**Detected attribute mismatches:**

- **gender:** expected boys; retrieved men, women

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 2617 | Tshirts | Red | Men | Summer | Sports |
| 2 | 11665 | Tshirts | Blue | Women | Fall | Casual |
| 3 | 15145 | Shirts | Navy Blue | Men | Fall | Casual |
| 4 | 46378 | Shirts | Blue | Men | Summer | Casual |
| 5 | 58808 | Shirts | Navy Blue | Men | Fall | Smart Casual |
| 6 | 22400 | Shirts | Blue | Men | Summer | Formal |
| 7 | 8816 | Shirts | Blue | Men | Fall | Casual |
| 8 | 13334 | Shirts | Blue | Men | Fall | Casual |
| 9 | 13333 | Shirts | Blue | Men | Fall | Casual |
| 10 | 51404 | Shirts | Blue | Men | Summer | Casual |


### Failure 4

- **Original query:** navy blue sweater for men
- **Query word count:** 5
- **Primary category:** No identified attribute mismatch

**Expected attributes:**

- gender: men, unisex
- articleType: sweaters
- baseColour: navy blue

**Detected attribute mismatches:**

- No explicit attribute mismatch detected.

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 18969 | Sweaters | Blue | Men | Fall | Casual |
| 2 | 11522 | Sweaters | Blue | Men | Fall | Casual |
| 3 | 23141 | Sweatshirts | Navy Blue | Men | Fall | Casual |
| 4 | 19551 | Sweatshirts | Blue | Men | Summer | Casual |
| 5 | 21120 | Sweaters | Purple | Men | Fall | Casual |
| 6 | 19327 | Sweatshirts | Navy Blue | Men | Fall | Casual |
| 7 | 18623 | Sweaters | Blue | Men | Fall | Casual |
| 8 | 5741 | Tshirts | Blue | Men | Summer | Casual |
| 9 | 19547 | Sweatshirts | Blue | Men | Fall | Casual |
| 10 | 14096 | Tshirts | Blue | Men | Fall | Casual |


### Failure 5

- **Original query:** red tshirt for boys
- **Query word count:** 4
- **Primary category:** Gender mismatch

**Expected attributes:**

- gender: boys
- articleType: tshirts
- baseColour: red

**Detected attribute mismatches:**

- **gender:** expected boys; retrieved men

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 24969 | Tshirts | Red | Men | Summer | Casual |
| 2 | 6690 | Tshirts | Red | Men | Summer | Casual |
| 3 | 2158 | Tshirts | Red | Men | Spring | Casual |
| 4 | 2349 | Tshirts | Red | Men | Fall | Casual |
| 5 | 18924 | Tshirts | Red | Men | Fall | Casual |
| 6 | 4090 | Tshirts | Red | Men | Summer | Casual |
| 7 | 17933 | Tshirts | Red | Men | Fall | Casual |
| 8 | 18616 | Tshirts | Red | Men | Fall | Sports |
| 9 | 18570 | Tshirts | Red | Men | Fall | Casual |
| 10 | 18240 | Tshirts | Red | Men | Fall | Casual |


### Failure 6

- **Original query:** kurta set for women
- **Query word count:** 4
- **Primary category:** Category mismatch

**Expected attributes:**

- gender: women, unisex
- articleType: kurta sets

**Detected attribute mismatches:**

- **articleType:** expected kurta sets; retrieved kurtas, kurtis, tunics

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 27270 | Kurtas | Maroon | Women | Fall | Ethnic |
| 2 | 46998 | Kurtas | Brown | Women | Summer | Ethnic |
| 3 | 24152 | Kurtas | Purple | Women | Fall | Ethnic |
| 4 | 27089 | Kurtas | Brown | Women | Summer | Ethnic |
| 5 | 54551 | Tunics | Blue | Women | Summer | Casual |
| 6 | 59375 | Kurtas | White | Women | Summer | Ethnic |
| 7 | 58660 | Kurtas | Green | Women | Summer | Ethnic |
| 8 | 54081 | Kurtis | Red | Women | Summer | Ethnic |
| 9 | 58691 | Kurtas | Green | Women | Summer | Ethnic |
| 10 | 47018 | Kurtas | Mustard | Women | Summer | Ethnic |


### Failure 7

- **Original query:** women's black sandals
- **Query word count:** 3
- **Primary category:** No identified attribute mismatch

**Expected attributes:**

- gender: women, unisex
- articleType: sandals
- baseColour: black

**Detected attribute mismatches:**

- No explicit attribute mismatch detected.

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 53136 | Heels | Black | Women | Winter | Casual |
| 2 | 45825 | Heels | Black | Women | Summer | Casual |
| 3 | 3578 | Sports Sandals | Black | Men | Summer | Casual |
| 4 | 27075 | Heels | Black | Women | Winter | Casual |
| 5 | 50783 | Heels | Black | Women | Winter | Casual |
| 6 | 12965 | Sandals | Black | Men | Fall | Casual |
| 7 | 12822 | Sandals | Black | Men | Fall | Casual |
| 8 | 47623 | Heels | Black | Women | Fall | Casual |
| 9 | 54143 | Heels | Black | Women | Winter | Casual |
| 10 | 43949 | Heels | Black | Women | Winter | Casual |


### Failure 8

- **Original query:** dark blue jeans
- **Query word count:** 3
- **Primary category:** Colour mismatch

**Expected attributes:**

- articleType: jeans
- baseColour: navy blue

**Detected attribute mismatches:**

- **baseColour:** expected navy blue; retrieved blue

**Top retrieved products:**

| Rank | Product ID | Article Type | Colour | Gender | Season | Usage |
|---:|---:|---|---|---|---|---|
| 1 | 24607 | Jeans | Blue | Women | Fall | Casual |
| 2 | 13672 | Jeans | Blue | Unisex | Fall | Casual |
| 3 | 13671 | Jeans | Blue | Unisex | Fall | Casual |
| 4 | 12338 | Jeans | Blue | Women | Fall | Casual |
| 5 | 56798 | Jeans | Blue | Men | Summer | Casual |
| 6 | 42594 | Jeans | Blue | Boys | Summer | Casual |
| 7 | 18180 | Jeans | Blue | Boys | Fall | Casual |
| 8 | 48388 | Jeans | Blue | Men | Summer | Casual |
| 9 | 12828 | Jeans | Blue | Men | Fall | Casual |
| 10 | 22784 | Jeans | Blue | Men | Fall | Casual |

## 6. Recommended Improvements

### A. Colour Retrieval
- Improve colour descriptions in text queries.
- Evaluate colour-specific retrieval performance.
- Consider attribute-aware reranking.

### B. Fine-Grained Category Retrieval
- Improve category and subcategory descriptions.
- Evaluate visually similar product categories separately.
- Consider category-aware filtering and reranking.

### C. Gender and Usage Retrieval
- Check whether gender and usage labels are consistently represented.
- Test queries with explicit gender and usage descriptions.

### D. Season Retrieval
- Examine whether season information is sufficiently represented.
- Evaluate seasonal retrieval independently.

### E. Query Understanding
- Test short queries against more descriptive queries.
- Consider query expansion or attribute extraction.

### F. Retrieval Evaluation
- Compare pretrained CLIP and fine-tuned CLIP on identical test queries.
- Evaluate attribute-filtered retrieval separately.
- Report Recall@5, Recall@10, MRR and nDCG@10.

## 7. Important Interpretation Notes

- These categories are diagnostic indicators, not proven root causes.
- Attribute mismatch counts can overlap across categories.
- Primary failure categories are mutually exclusive by design.
- A complete miss means Recall@10 equals zero under the evaluation relevance rule.
- This report analyses standard fine-tuned CLIP results, not filtered results.
- Retrieved metadata is shown in retrieval rank order.

## 8. Conclusion

The human evaluation set contains 100 queries, with 8 complete misses and 92 queries with at least one relevant retrieval within the top 10 results.

The attribute mismatch and query-level analysis can help identify areas for further improvement in the multimodal retrieval pipeline.