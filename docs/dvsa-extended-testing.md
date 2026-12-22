
# DVSA API – Extended Testing

## 1. Objective
Investigate the DVSA MOT History API's ability to retrieve historical MOT defects, advisories, failures and mileage records using vehicles with more extensive MOT histories.

## 2. Test Overview
- Authentication: Successful
- API response: HTTP 200
- Vehicle lookup: Successful
- Multiple historical MOT records: Retrieved
- Defect descriptions: Retrieved
- Defect classifications: Retrieved

## 3. Defect Data Structure

Each MOT test can contain a `defects` array.

Individual defect records contain:
- `dangerous`
- `text`
- `type`

## 4. Defect Classifications Identified

- ADVISORY
- MINOR
- MAJOR
- PRS
- USER ENTERED

## 5. Examples of Retrieved Defects

| Description | Classification |
|---|---|
| Tyre worn close to legal limit | ADVISORY |
| Tyre cracking or perishing | ADVISORY |
| Track rod end ball joint with slight play | ADVISORY |
| Slightly damaged wing mirror | MINOR |
| Fractured or broken coil spring | MAJOR |
| Windscreen washer not working | PRS |
| Headlamp not working | PRS |

## 6. Additional Historical Information

The API successfully retrieved:
- MOT test completion dates
- MOT expiry dates
- Recorded mileage
- Test results
- Historical defects and advisories

## 7. Live API Integration Testing

Following implementation of the DVSA integration in the FastAPI backend, the MOT History endpoint was tested using live API credentials and real vehicle registrations.

### 7.1 Recent Vehicle Test

The endpoint was tested using registration `PX24XRB`.

- HTTP response: 200
- Vehicle: Land Rover Range Rover HSE D MHEV Auto
- Registration year: 2024
- MOT due date: 28 February 2027

The response successfully returned vehicle information. However, no historical MOT test records were available, which was consistent with the vehicle's first MOT not yet being due at the time of testing.

### 7.2 Historical Vehicle Test

A second test used registration `AY59ZDM`, a 2009 Renault Modus with an established MOT history.

- HTTP response: 200
- Vehicle: Renault Modus
- Fuel type: Petrol
- Historical MOT records: 18
- Most recent recorded mileage: 60,014 miles
- Most recent test result: PASSED
- Most recent test date: 7 March 2026

The returned records included historical passed and failed inspections, recorded mileage, expiry dates and associated defect descriptions.

Examples included tyre wear advisories, a fractured coil spring classified as MAJOR, and lighting and washer defects recorded as PRS.

### 7.3 Backend Integration and Automated Testing

The DVSA API was integrated into the FastAPI backend through the endpoint:

`POST /api/v1/vehicles/mot-history`

The implementation uses OAuth 2.0 client credentials authentication, caches access tokens and handles authentication failures, connection errors, timeouts and unsuccessful API responses.

Automated tests were added using mocked external API responses. All 12 backend tests passed, including five new tests covering successful MOT history retrieval, invalid registrations, missing records, API errors and timeouts.

These tests verified the endpoint's behaviour independently of the live DVSA service.

## 8. Data Limitations

- MOT defects represent inspection findings, not confirmed underlying mechanical diagnoses.
- Historical advisories do not establish whether an issue was subsequently repaired.
- Mileage readings are recorded at individual inspection dates.
- Empty defect arrays do not establish that a vehicle has no underlying mechanical faults.
- MOT records do not consistently provide verified repair outcomes.

## 9. Conclusion

Extended testing confirmed that the DVSA MOT History API can retrieve detailed historical inspection information, including advisories, minor and major defects, PRS records and historical MOT failures. This information can provide supporting evidence for vehicle profiling and preventative maintenance recommendations, subject to the limitations of MOT inspection data.
