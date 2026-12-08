
# 2024 DVSA MOT Dataset – Data Quality Audit

## 1. Purpose

This document records the investigation and preparation of the 2024 DVSA bulk MOT testing dataset for the vehicle fault recommendation project.

The purpose of the audit is to assess the structure, consistency and suitability of the available MOT data before using it for machine-learning development.

Particular attention is given to duplicate records, missing lookup information, relationships between MOT test outcomes and individual failure items, and the reliability of potential training labels.

## 2. Data Sources

### 2.1 DVSA MOT Testing Results (2024)

The MOT testing results dataset contains monthly records of individual MOT tests.

Relevant fields include:

- `test_id`: Unique identifier for an MOT test.
- `vehicle_id`: Anonymised vehicle identifier.
- `test_date`: Date of the MOT test.
- `test_class_id`: Vehicle test class.
- `test_type`: Type of MOT test.
- `test_result`: Overall MOT test outcome.
- `test_mileage`: Recorded mileage.
- `make` and `model`: Vehicle manufacturer and model.
- `fuel_type`: Vehicle fuel type.

### 2.2 DVSA MOT Testing Failure Items (2024)

The failure-item dataset contains individual defect and advisory records associated with MOT tests.

Relevant fields include:

- `test_id`: Links the record to its corresponding MOT test.
- `rfr_id`: Reason for Rejection identifier.
- `rfr_type_code`: Classification of the individual item.
- `mot_test_rfr_location_type_id`: Identifies the location associated with the defect.
- `dangerous_mark`: Indicates whether the item has a dangerous designation.

### 2.3 DVSA MOT Lookup Data

The lookup data provides descriptions and classifications for individual RFR identifiers.

The investigation initially used the lookup tables supplied in the original DVSA lookup archive. However, some identifiers present in the 2024 failure-item data were missing.

A newer individual MOT testing item-detail extract was subsequently obtained from the DVSA open data portal and used in the audit.

The updated extract contained 21,105 records, compared with 21,069 in the original lookup.


## 3. Data Processing and Cleaning

### 3.1 Monthly Data Processing

The 2024 datasets are divided into 12 monthly CSV files. A Python auditing script was developed to process each month individually and combine the results into full-year audit outputs.

The script uses Pandas to load, clean, filter and join the datasets.

All records are initially loaded using string data types to maintain consistency across identifiers and categorical fields.

### 3.2 Data Cleaning

Several cleaning procedures were applied during the audit:

- Repeated header rows appearing within some CSV files were removed.
- Exact duplicate MOT result rows were removed.
- Test IDs containing multiple conflicting result records were excluded from the results dataset to avoid ambiguous test outcomes.
- Failure-item records were provisionally deduplicated using a combination of `test_id`, `rfr_id`, `rfr_type_code`, `mot_test_rfr_location_type_id` and `completed_date`.

The failure-item deduplication approach is provisional. Repeated records are not automatically assumed to be erroneous, so the implications of this approach must be considered when preparing the final modelling dataset.

### 3.3 Linking the Datasets

The audit uses two main joins to connect the MOT data.

**MOT results and failure items**

Failure-item records are linked to their corresponding MOT test results using `test_id`.

This allows individual defects and advisories to be associated with the overall MOT outcome and vehicle information.

**Failure items and defect lookup**

Failure-item records are linked to the DVSA item-detail lookup using both `rfr_id` and `test_class_id`.

Using both fields is important because an RFR identifier may have different definitions across vehicle classes.

The lookup join was validated as a many-to-one relationship to prevent duplicate lookup entries from multiplying failure records.

### 3.4 Vehicle Class Filtering

The audit focuses on Class 4 vehicles.

After the results and failure-item datasets are linked, records are restricted to tests identified as Class 4.

This provides a consistent vehicle-class scope for the initial investigation and avoids applying defect definitions from unrelated vehicle classes.


## 4. Data Quality Audit Findings

### 4.1 Full-Year Audit Results

The full-year audit successfully processed all 12 monthly datasets for 2024, focusing on Class 4 MOT tests.

The audit generated three summary outputs:

- `class4_label_outcomes_2024.csv`: Breakdown of individual failure-item types against overall MOT test outcomes.
- `class4_label_categories_2024.csv`: Breakdown of failure-item types against their associated defect categories.
- `class4_label_summary_2024.csv`: Monthly summary of test counts, failure records and data-quality issues.

The audit completed successfully for all 12 months.

### 4.2 Missing Lookup Entries

The original lookup table contained missing identifiers that prevented some 2024 failure-item records from being matched to their corresponding defect descriptions.

After obtaining the updated DVSA item-detail extract, the number of unmatched Class 4 records was substantially reduced.

The final audit identified six unmatched records across the year:

- April 2024: Five records involving RFR identifiers 40098, 40105 and 40323.
- August 2024: One record involving RFR identifier 40652.

Investigation showed that these identifiers have definitions for other vehicle classes in the available lookup data, but no corresponding Class 4 definitions.

These records were not assigned descriptions from other vehicle classes because doing so could introduce incorrect defect classifications.

A separate output, `class4_unmatched_lookup_records_2024.csv`, was created to preserve the six records alongside their associated test and vehicle information.

### 4.3 Missing Defect Categories

Across the full-year audit, no records that successfully matched the lookup table had missing defect categories.

This indicates that the updated lookup provides category information for all successfully matched records.

### 4.4 MOT Outcome and Failure-Item Relationships

The audit also examined the relationship between individual failure-item classifications and overall MOT test outcomes.

Two combinations were identified for further investigation:

- Records classified as failure items (`F`) associated with overall MOT passes (`P`).
- Records classified as PRS items (`P`) associated with overall MOT failures (`F`).

These combinations occur throughout the dataset and should not automatically be treated as incorrect records.

Further investigation is required to understand how retests, rectification at the testing station and individual failure-item classifications affect the relationship between these fields.

This is particularly important before using individual failure-item records as supervised machine-learning labels.

## 5. Dataset Limitations and Implications for Machine Learning

### 5.1 MOT Records Are Not Confirmed Mechanical Faults

An important limitation of the DVSA MOT dataset is that recorded defects and Reasons for Rejection do not necessarily represent confirmed underlying mechanical faults.

MOT records describe defects identified during statutory vehicle inspections. They do not consistently establish the root cause of a problem, whether a repair was completed or whether a particular component was replaced.

Similarly, advisories indicate potential issues that may require attention but do not necessarily mean that a vehicle has a confirmed fault.

Therefore, MOT defect descriptions must be treated as historical inspection evidence rather than definitive diagnostic labels.

### 5.2 Duplicate Records

The audit identified substantial numbers of repeated records within the original datasets.

Although exact duplicates and conflicting result records have been handled during the initial audit, the failure-item deduplication approach remains provisional.

Further investigation is required to establish whether repeated records represent genuine observations or data duplication before finalising the model-training dataset.

### 5.3 Vehicle and Lookup Inconsistencies

The six unmatched records demonstrate that some identifiers in the 2024 failure-item data do not have corresponding Class 4 definitions in the available lookup extract.

One of the remaining records also contains vehicle information that appears inconsistent with its recorded vehicle model and class. This requires further validation before deciding whether the record should be excluded.

These cases highlight the importance of checking vehicle information and lookup relationships rather than relying solely on individual identifiers.

### 5.4 Implications for Model Development

The findings indicate that additional preparation is required before the dataset can be used for supervised machine learning.

In particular:

- Fault categories must be selected based on the availability and reliability of their associated records.
- Records with unresolved or ambiguous classifications must be investigated or excluded where appropriate.
- Duplicate handling decisions must be finalised.
- The distinction between failures, advisories, minor defects and other MOT outcomes must be preserved.
- Model predictions must be presented as potential fault recommendations rather than confirmed diagnoses.

The quality and limitations of the available labels will influence the scope of the classification model and how its performance can be evaluated.

## 6. Remaining Work

The following tasks are planned before machine-learning development:

1. Complete the investigation of unresolved lookup and vehicle information.
2. Finalise the duplicate-handling methodology.
3. Analyse the distribution and balance of potential fault categories.
4. Select suitable categories and establish criteria for including records.
5. Prepare and validate the model-ready dataset.
6. Document the final data preparation decisions.

Once these tasks are complete, development can progress to the rule-based baseline and the supervised machine-learning model using TF-IDF and Logistic Regression.
