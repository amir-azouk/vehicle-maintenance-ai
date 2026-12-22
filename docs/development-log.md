# Motorwise – Development Log

## 1. Project Overview

Motorwise is a UK-focused vehicle fault recommendation and preventative maintenance web application. The project aims to help vehicle owners understand potential fault categories using vehicle information and reported symptoms, while providing a separate system for tracking routine maintenance.

The application combines vehicle information retrieved through government APIs, machine-learning-based defect classification and, in a later development stage, rules-based preventative maintenance recommendations.

The project is being developed using Python, FastAPI, React, JavaScript and scikit-learn.

## 2. Development Timeline

### November–December 2026: Initial Research and Data Preparation

- Established the project scope, research direction and technical requirements.
- Obtained access to the DVLA Vehicle Enquiry Service API and DVSA MOT History API.
- Downloaded the 2024 DVSA bulk MOT testing results and failure-item datasets.
- Investigated the structure, completeness and consistency of the available MOT data.
- Developed data-processing scripts to clean, combine and audit the monthly datasets.
- Investigated missing lookup entries, duplicate records and relationships between MOT outcomes and individual defect records.
- Developed a fault-family mapping to organise individual DVSA defect descriptions into broader categories.

**Related documentation:**
- `data-quality-audit.md`

### December 2026: Machine Learning Development

- Prepared datasets for vehicle defect classification.
- Investigated class imbalance and the availability of unique defect descriptions across fault families.
- Developed a TF-IDF and Logistic Regression classification baseline.
- Implemented a component-aware classification experiment incorporating component category information.
- Evaluated Logistic Regression and LinearSVC using leave-one-description-out cross-validation.
- Compared model performance using accuracy, macro-precision, macro-recall and macro-F1.
- Investigated prediction errors and limitations affecting model generalisation.
- Selected component-aware Logistic Regression as the provisional best-performing configuration based on observed macro-F1.

**Related documentation:**
- `model_experiment_results.md`

### December 2026: Backend Development

- Established a FastAPI backend to serve the vehicle defect classification model.
- Implemented a health-check endpoint.
- Developed the MOT defect prediction endpoint.
- Implemented model loading and prediction ranking.
- Added response explanations clarifying that ranking scores are not calibrated probabilities.
- Added automated backend tests.
- Configured CORS to allow communication between the React frontend and backend.

### December 2026: Frontend Development

- Created the React and Vite frontend.
- Developed the initial Motorwise dashboard.
- Implemented the MOT defect analysis form with six supported component categories.
- Connected the frontend to the FastAPI prediction endpoint.
- Implemented loading, error and prediction result states.
- Added the vehicle registration lookup interface.

### December 2026: DVLA API Integration

- Integrated the DVLA Vehicle Enquiry Service API into the FastAPI backend.
- Implemented registration number validation and request handling.
- Tested the endpoint using a valid vehicle registration.
- Connected the React frontend to the vehicle lookup endpoint.
- Displayed retrieved vehicle information, including make, registration, year of manufacture, fuel type, colour and engine capacity.
- Added lookup success and error feedback.
- Implemented responsive styling for the vehicle lookup interface.

**Related documentation:**
- `dvla-api-testing.md`

## 3. Data Collection and Preparation

The primary modelling dataset is derived from the 2024 DVSA bulk MOT testing results and failure-item records.

The data was investigated and processed to identify usable defect descriptions, establish relationships between MOT tests and failure items, and assess the suitability of potential classification labels.

The MOT data represents historical inspection results and recorded defects. It does not represent a dataset of confirmed mechanical diagnoses or driver-reported symptoms.

Further details are recorded in `data-quality-audit.md`.

## 4. Fault Taxonomy Development

A fault-family mapping was developed to organise individual DVSA Reason for Rejection identifiers and descriptions into broader fault categories.

The mapping process considered component categories, description consistency and ambiguous descriptions.

The taxonomy supports the classification experiments and provides a structured basis for displaying fault categories in the application.

## 5. Machine Learning Development

The initial modelling approach uses TF-IDF to represent defect descriptions numerically and supervised machine-learning algorithms to classify them into fault families.

Logistic Regression and LinearSVC were evaluated using text-only and component-aware configurations.

The component-aware Logistic Regression model achieved the highest observed macro-F1 score in the cross-validation comparison. However, the difference between it and component-aware LinearSVC was small, and statistical significance was not established.

The current experiment concerns MOT defect classification. It should not be interpreted as a completed evaluation of driver-reported symptom diagnosis.

Full methodology, results and limitations are documented in `model_experiment_results.md`.

## 6. Backend Development

The backend is implemented using FastAPI.

Current functionality includes:

- Health-check endpoint.
- MOT defect prediction endpoint.
- Loading the trained classification model.
- Ranking predicted fault families.
- Returning alternative predictions and explanatory information.
- DVLA vehicle lookup endpoint.
- Request validation and error handling.
- CORS configuration for frontend communication.

Automated tests have been developed for the backend endpoints.

## 7. Frontend Development

The frontend is implemented using React and Vite.

The current interface includes:

- Motorwise dashboard.
- Vehicle overview and registration lookup.
- MOT defect analysis form.
- Six supported component categories.
- Prediction results and alternative fault rankings.
- Loading and error feedback.
- Responsive styling.

## 8. API Integration

### DVLA Vehicle Enquiry Service

The DVLA API has been integrated to retrieve vehicle information using a registration number.

The backend validates the registration and forwards the request to the DVLA service. The frontend displays the returned vehicle details.

### DVSA MOT History API

Initial API investigation and extended testing have been documented.

Further integration is planned to retrieve historical MOT information and incorporate relevant vehicle inspection history into the application.

Related documentation:
- `dvla-api-testing.md`
- `dvsa-extended-testing.md`

## 9. Testing and Validation

Testing completed so far includes:

- Data-quality and consistency checks.
- Machine-learning evaluation using held-out data and cross-validation.
- Comparison of classification algorithms and feature configurations.
- Backend automated tests.
- Manual testing of the MOT prediction endpoint.
- Manual testing of the DVLA vehicle lookup endpoint.
- Frontend linting and production build checks.
- Manual testing of frontend-to-backend integration.

Testing results and limitations are recorded in the relevant documentation and test outputs.

## 10. Current Development Status

The project currently has a working React frontend connected to a FastAPI backend.

The backend supports MOT defect classification and DVLA vehicle lookup. The frontend allows users to enter vehicle registration details, retrieve vehicle information and submit defect descriptions for classification.

The initial machine-learning experiments have been completed and documented. The current classification model remains provisional, with limitations relating to dataset size, class imbalance and the distinction between MOT defects and driver-reported symptoms.

## 11. Next Steps

- Integrate DVSA MOT history retrieval into the backend.
- Connect DVSA MOT history to the vehicle lookup workflow.
- Design and implement the vehicle maintenance history interface.
- Develop the preventative maintenance planner.
- Expand the symptom-to-fault recommendation functionality using suitable evidence and data.
- Conduct further functional, integration and safety testing.
- Evaluate the completed application against the project objectives.
