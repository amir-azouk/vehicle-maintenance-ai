
import { useEffect, useMemo, useState } from 'react'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'
const EMPTY_MOT_TESTS = []

const components = [
  'Brakes',
  'Suspension',
  'Tyres',
  'Lighting',
  'Steering',
  'Visibility',
]

const navigation = [
  ['Dashboard', 'dashboard'],
  ['Fault analysis', 'fault-analysis'],
  ['Symptom analysis', 'symptom-analysis'],
  ['My vehicles', 'my-vehicles'],
  ['MOT history', 'mot-history'],
  ['Maintenance', 'maintenance'],
]

function formatDate(value) {
  if (!value) return 'Not available'

  const date = new Date(value)

  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  })
}

function getMotResultClass(result) {
  const normalisedResult = result?.trim().toLowerCase()

  if (normalisedResult === 'passed') return 'passed'
  if (normalisedResult === 'failed') return 'failed'

  return 'unknown'
}

function App() {
  const [activePage, setActivePage] = useState('Dashboard')

  // MOT prediction
  const [description, setDescription] = useState('')
  const [component, setComponent] = useState('Brakes')
  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')

    // DRIVER-REPORTED SYMPTOM ANALYSIS
  const [symptomDescription, setSymptomDescription] = useState('')
  const [symptomTiming, setSymptomTiming] = useState('')
  const [symptomSeverity, setSymptomSeverity] = useState('Moderate')
  const [symptomLoading, setSymptomLoading] = useState(false)
  const [symptomPrediction, setSymptomPrediction] = useState(null)
  const [symptomError, setSymptomError] = useState('')

  // DVLA vehicle lookup
  const [registration, setRegistration] = useState(
    () => localStorage.getItem('motorwise-registration') || ''
  )
  const [vehicleLoading, setVehicleLoading] = useState(false)
  const [vehicle, setVehicle] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('motorwise-vehicle')) || null
    } catch {
      return null
    }
  })
  const [savedVehicles, setSavedVehicles] = useState(() => {
  try {
    return JSON.parse(
      localStorage.getItem('motorwise-saved-vehicles')
    ) || []
  } catch {
    return []
  }
})
  const [vehicleError, setVehicleError] = useState('')

  // DVSA MOT history
    const [motHistory, setMotHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('motorwise-mot-history')) || null
    } catch {
      return null
    }
  })

  const [motHistoryRegistration, setMotHistoryRegistration] = useState(
    () => localStorage.getItem('motorwise-mot-history-registration') || ''
  )

  const [motHistoryLoading, setMotHistoryLoading] = useState(false)
  const [motHistoryError, setMotHistoryError] = useState('')

  // SAVE VEHICLE INFORMATION IN THE BROWSER

  useEffect(() => {
  localStorage.setItem(
    'motorwise-saved-vehicles',
    JSON.stringify(savedVehicles)
  )
}, [savedVehicles])

  useEffect(() => {
    if (registration) {
      localStorage.setItem('motorwise-registration', registration)
    } else {
      localStorage.removeItem('motorwise-registration')
    }
  }, [registration])

  useEffect(() => {
    if (vehicle) {
      localStorage.setItem('motorwise-vehicle', JSON.stringify(vehicle))
    } else {
      localStorage.removeItem('motorwise-vehicle')
    }
  }, [vehicle])

    useEffect(() => {
    if (motHistory && motHistoryRegistration) {
      localStorage.setItem(
        'motorwise-mot-history',
        JSON.stringify(motHistory)
      )
      localStorage.setItem(
        'motorwise-mot-history-registration',
        motHistoryRegistration
      )
    } else {
      localStorage.removeItem('motorwise-mot-history')
      localStorage.removeItem('motorwise-mot-history-registration')
    }
  }, [motHistory, motHistoryRegistration])

    const normaliseRegistration = (value) =>
    (value || '').replace(/\s+/g, '').toUpperCase()

  const motHistoryMatchesVehicle =
    normaliseRegistration(motHistoryRegistration) ===
    normaliseRegistration(vehicle?.registrationNumber || registration)

  const motTests = motHistoryMatchesVehicle
    ? motHistory?.motTests ?? EMPTY_MOT_TESTS
    : EMPTY_MOT_TESTS
    
  const latestMot = motTests[0] ?? null

  const latestMileage = useMemo(() => {
    const record = motTests.find((test) => test.odometerValue)

    return record
      ? `${Number(record.odometerValue).toLocaleString('en-GB')} ${record.odometerUnit || 'miles'}`
      : 'Not available'
  }, [motTests])

    const mileageHistory = useMemo(() => {
      const validRecords = motTests.filter((test) => {
        return (
          test.odometerValue &&
          Number.isFinite(Number(test.odometerValue)) &&
          Number(test.odometerValue) > 0 &&
          test.completedDate
        )
      })

      // Use the unit from the newest valid MOT mileage record.
      const latestUnit = validRecords[0]?.odometerUnit

      // Only compare records using the same explicitly returned unit.
      const consistentRecords = validRecords.filter(
        (test) => test.odometerUnit === latestUnit
      )

      return consistentRecords.slice().reverse()
    }, [motTests])

  const mileageChartPoints = useMemo(() => {
    if (mileageHistory.length < 2) return []

    const values = mileageHistory.map((test) =>
      Number(test.odometerValue)
    )

    const minMileage = Math.min(...values)
    const maxMileage = Math.max(...values)
    const mileageRange = maxMileage - minMileage || 1

    return mileageHistory.map((test, index) => ({
      x: 30 + (index / (mileageHistory.length - 1)) * 540,
      y: 130 - (
        ((Number(test.odometerValue) - minMileage) / mileageRange) * 100
      ),
      mileage: Number(test.odometerValue),
      date: test.completedDate,
    }))
  }, [mileageHistory])

  function navigateTo(page, sectionId) {
    setActivePage(page)

    window.setTimeout(() => {
      document.getElementById(sectionId)?.scrollIntoView({
        behavior: 'smooth',
        block: 'start',
      })
    }, 0)
  }

  // MOT DEFECT PREDICTION

  async function handleSubmit(event) {
    event.preventDefault()

    setLoading(true)
    setPrediction(null)
    setError('')

    try {
      const response = await fetch(`${API_BASE}/api/v1/mot/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          description,
          component_category: component,
        }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Unable to analyse this defect.'
        )
      }

      setPrediction(data)
    } catch (err) {
      setError(
        err.message || 'Unable to connect to the prediction service.'
      )
    } finally {
      setLoading(false)
    }
  }

  function handleDescriptionChange(event) {
    setDescription(event.target.value)
    setPrediction(null)
    setError('')
  }

    async function handleSymptomSubmit(event) {
    event.preventDefault()

    setSymptomLoading(true)
    setSymptomPrediction(null)
    setSymptomError('')

    try {
      const response = await fetch(
        `${API_BASE}/api/v1/symptoms/analyse`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            description: symptomDescription,
            timing: symptomTiming,
            severity: symptomSeverity,
            vehicle: vehicle
              ? {
                  make: vehicle.make,
                  registration: vehicle.registrationNumber || registration,
                  year: vehicle.yearOfManufacture,
                  fuel_type: vehicle.fuelType,
                  engine_capacity: vehicle.engineCapacity,
                }
              : null,
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Unable to analyse these symptoms.'
        )
      }

      setSymptomPrediction(data)
    } catch (err) {
      setSymptomError(
        err.message || 'Unable to connect to the symptom analysis service.'
      )
    } finally {
      setSymptomLoading(false)
    }
  }

  

  // DVLA VEHICLE LOOKUP

 
  async function handleVehicleLookup(event) {
    event.preventDefault()

    const lookupRegistration = registration
      .replace(/\s+/g, '')
      .toUpperCase()

    setVehicleLoading(true)
    setVehicle(null)
    setVehicleError('')
    setMotHistory(null)
    setMotHistoryRegistration('')
    setMotHistoryError('')

    try {
      // STEP 1: Retrieve vehicle details from DVLA
      const response = await fetch(
        `${API_BASE}/api/v1/vehicles/lookup`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            registration: lookupRegistration,
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Unable to retrieve vehicle information.'
        )
      }

      // Keep the DVLA information even if the DVSA request fails.
      setVehicle(data)

      const confirmedRegistration =
        data.registrationNumber || lookupRegistration

      setRegistration(confirmedRegistration)

      const normalisedRegistration = confirmedRegistration
  .replace(/\s+/g, '')
  .toUpperCase()

setSavedVehicles((previousVehicles) => {
  const existingVehicle = previousVehicles.find(
    (savedVehicle) =>
      savedVehicle.registration === normalisedRegistration
  )

  const updatedVehicle = {
    registration: normalisedRegistration,
    vehicle: data,
    motHistory: existingVehicle?.motHistory || null,
    savedAt: existingVehicle?.savedAt || new Date().toISOString(),
  }

  return [
    ...previousVehicles.filter(
      (savedVehicle) =>
        savedVehicle.registration !== normalisedRegistration
    ),
    updatedVehicle,
  ]
})

      // STEP 2: Automatically retrieve MOT history from DVSA
      setMotHistoryLoading(true)

      try {
        const motResponse = await fetch(
          `${API_BASE}/api/v1/vehicles/mot-history`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              registration: confirmedRegistration
                .replace(/\s+/g, '')
                .toUpperCase(),
            }),
          }
        )

        const motData = await motResponse.json()

        if (!motResponse.ok) {
          throw new Error(
            motData.detail || 'Unable to retrieve MOT history.'
          )
        }

        setMotHistory(motData)
        setMotHistoryRegistration(
          confirmedRegistration.replace(/\s+/g, '').toUpperCase()
        )
        setSavedVehicles((previousVehicles) =>
          previousVehicles.map((savedVehicle) =>
            savedVehicle.registration === normalisedRegistration
              ? {
                  ...savedVehicle,
                 motHistory: motData,
                }
              : savedVehicle
          )
        )
      } catch (motError) {
        setMotHistoryError(
          motError.message ||
            'Unable to connect to the DVSA MOT history service.'
        )
      } finally {
        setMotHistoryLoading(false)
      }
    } catch (err) {
      setVehicleError(
        err.message || 'Unable to connect to the DVLA service.'
      )
    } finally {
      setVehicleLoading(false)
    }
  }


  function handleRegistrationChange(event) {
    setRegistration(event.target.value.toUpperCase())
    setVehicle(null)
    setVehicleError('')
    setMotHistory(null)
    setMotHistoryRegistration('')
    setMotHistoryError('')
  }

  function clearVehicle() {
    setVehicle(null)
    setRegistration('')
    setVehicleError('')
    setMotHistory(null)
    setMotHistoryRegistration('')
    setMotHistoryError('')
  }
  function handleSelectSavedVehicle(savedVehicle) {
  setRegistration(savedVehicle.registration)
  setVehicle(savedVehicle.vehicle)
  setMotHistory(savedVehicle.motHistory || null)

  setMotHistoryRegistration(
    savedVehicle.motHistory
      ? savedVehicle.registration
      : ''
  )
  setVehicleError('')
  setMotHistoryError('')
  setPrediction(null)
  setError('')
  setActivePage('Dashboard')

}

  function handleRemoveSavedVehicle(registrationToRemove) {
    const normalisedRegistration =
      normaliseRegistration(registrationToRemove)

    const activeRegistration = normaliseRegistration(
      vehicle?.registrationNumber || registration
    )

    setSavedVehicles((previousVehicles) =>
      previousVehicles.filter(
        (savedVehicle) =>
          savedVehicle.registration !== normalisedRegistration
      )
    )

    // Clear the dashboard if the removed vehicle was active.
    if (activeRegistration === normalisedRegistration) {
      clearVehicle()
    }


}

  // DVSA MOT HISTORY LOOKUP

  async function handleMotHistoryLookup() {
    if (!vehicle) return

    setMotHistoryLoading(true)
    setMotHistoryError('')

    try {
      const response = await fetch(
        `${API_BASE}/api/v1/vehicles/mot-history`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            registration: (
              vehicle.registrationNumber || registration
            )
              .trim()
              .toUpperCase(),
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Unable to retrieve MOT history.'
        )
      }

      setMotHistory(data)
      setMotHistoryRegistration(
        (vehicle.registrationNumber || registration)
          .replace(/\s+/g, '')
          .toUpperCase()
      )

      setSavedVehicles((previousVehicles) =>
        previousVehicles.map((savedVehicle) =>
         savedVehicle.registration === normalisedRegistration
           ? {
               ...savedVehicle,
                motHistory: data,
             }
            : savedVehicle
        )
      )
    } catch (err) {
      setMotHistoryError(
        err.message ||
          'Unable to connect to the DVSA MOT history service.'
      )
    } finally {
      setMotHistoryLoading(false)
    }
  }

  const normalisedRegistration = normaliseRegistration(
  vehicle?.registrationNumber || registration
)


  const motStatus = vehicle?.motStatus || 'Not retrieved'

  return (
    <div className="app-shell">

      {/* TOP NAVIGATION */}

      <header className="site-header">
        <a
          className="brand"
          href="#dashboard"
          onClick={() => setActivePage('Dashboard')}
        >
          <span className="brand-mark">M</span>
          <strong>motorwise</strong>
        </a>

        <nav className="main-nav" aria-label="Main navigation">
          {navigation.map(([label, id]) => (
            <button
              key={id}
              className={`nav-link ${
                activePage === label ? 'active' : ''
              }`}
              onClick={() => navigateTo(label, id)}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="header-status">
          <span className="status-dot" />
          Services online
          <span className="avatar">AM</span>
        </div>
      </header>

      <main className="page-content" id="dashboard">

        {/* PAGE HEADING */}

        <section className="page-heading">
          <div>
            <span className="eyebrow">
              VEHICLE OWNERSHIP, MADE CLEARER
            </span>

            <h1>Your vehicle dashboard</h1>

            <p>
              Keep track of vehicle information, MOT history and
              potential maintenance needs.
            </p>
          </div>

          <span className="live-label">
            LIVE VEHICLE DATA WHEN AVAILABLE
          </span>
        </section>

        {/* VEHICLE BANNER AND DVLA LOOKUP */}

        <section className="vehicle-banner" id="my-vehicles">
          <div className="vehicle-banner-content">
            <span className="banner-eyebrow">YOUR VEHICLE</span>

            {vehicle ? (
              <>
                <h2>
                  {[vehicle.make, (motHistoryMatchesVehicle ? motHistory?.model : null)]
                    .filter(Boolean)
                    .join(' ') || 'Vehicle'}
                  {vehicle.yearOfManufacture
                    ? ` · ${vehicle.yearOfManufacture}`
                    : ''}
                </h2>

                <p>
                  Vehicle details retrieved from the DVLA vehicle
                  enquiry service.
                </p>
              </>
            ) : (
              <>
                <h2>Find your vehicle</h2>

                <p>
                  Enter your registration to retrieve official vehicle
                  details.
                </p>
              </>
            )}

            <form
              className="lookup-form"
              onSubmit={handleVehicleLookup}
            >
              <label className="sr-only" htmlFor="registration">
                Vehicle registration
              </label>

              <input
                id="registration"
                type="text"
                value={registration}
                onChange={handleRegistrationChange}
                placeholder="e.g. AB12 CDE"
                maxLength={10}
                required
              />

              <button type="submit" disabled={vehicleLoading}>
                {vehicleLoading ? 'Searching...' : 'Find vehicle'}
                <span aria-hidden="true">→</span>
              </button>

              {vehicle && (
                <button
                  type="button"
                  className="clear-button"
                  onClick={clearVehicle}
                >
                  Remove vehicle
                </button>
              )}
            </form>

            {savedVehicles.length > 0 && (
              <div className="saved-vehicles">
               <h3>Saved vehicles</h3>

                <div className="saved-vehicles-list">
                    {savedVehicles.map((savedVehicle) => (
                  <div
                      className="saved-vehicle-card"
                     key={savedVehicle.registration}
                  >
                      <button
                        type="button"
                       className={`saved-vehicle-button ${
                         normaliseRegistration(registration) ===
                         savedVehicle.registration
                           ? 'active'
                           : ''
                       }`}
                       onClick={() => handleSelectSavedVehicle(savedVehicle)}
                     >
                       <strong>
                          {savedVehicle.vehicle.make || 'Vehicle'}
                       </strong>

                        <span>{savedVehicle.registration}</span>
                     </button>

                     <button
                       type="button"
                       className="remove-saved-vehicle"
                       onClick={() =>
                          handleRemoveSavedVehicle(savedVehicle.registration)
                        }
                       aria-label={`Remove ${savedVehicle.registration}`}
                      >
                       Remove
                      </button>
                    </div>
                 ))}
               </div>
             </div>
            )}

            {vehicleError && (
              <p className="inline-error" role="alert">
                {vehicleError}
              </p>
            )}

            {vehicleLoading && (
              <p className="inline-success" role="status">
                Retrieving vehicle information from the DVLA...
              </p>
            )}

            {vehicle && !vehicleLoading && !motHistoryError && (
              <p className="inline-success" role="status">
                Vehicle successfully retrieved from the DVLA.
              </p>
            )}

            {vehicle && !vehicleLoading && motHistoryError && (
              <p className="inline-success" role="status">
                Vehicle successfully retrieved from the DVLA. However, MOT history
                could not be retrieved from the DVSA.
              </p>
            )}
          </div>

          {vehicle && (
            <div className="vehicle-specs">
              <div>
                <span>REGISTRATION</span>
                <strong>
                  {vehicle.registrationNumber || registration}
                </strong>
              </div>

              <div>
                <span>FUEL TYPE</span>
                <strong>{vehicle.fuelType || 'Not available'}</strong>
              </div>

              <div>
                <span>COLOUR</span>
                <strong>{vehicle.colour || 'Not available'}</strong>
              </div>

              <div>
                <span>ENGINE</span>
                <strong>
                  {vehicle.engineCapacity
                    ? `${Number(vehicle.engineCapacity).toLocaleString('en-GB')} cc`
                    : 'Not available'}
                </strong>
              </div>

              <div>
                <span>TAX STATUS</span>
                <strong>{vehicle.taxStatus || 'Not available'}</strong>
              </div>

              <div>
                <span>MOT STATUS</span>
                <strong>{vehicle.motStatus || 'Not available'}</strong>
              </div>
            </div>
          )}
        </section>

        {/* SUMMARY CARDS */}

        <section className="summary-grid" aria-label="Vehicle summary">
          <article className="summary-card">
            <span>MOT STATUS</span>
            <strong>{motStatus}</strong>
            <small>
              {vehicle
                ? 'DVLA vehicle record'
                : 'Retrieve vehicle details to view'}
            </small>
          </article>

          <article className="summary-card">
            <span>LAST MOT</span>
              <strong>
              {latestMot?.completedDate
                ? formatDate(latestMot.completedDate)
                : 'Not retrieved'}
            </strong>
            <small>
              Result: {latestMot?.testResult || 'Not available'}
            </small>
            <small>
              Expiry: {latestMot?.expiryDate
                ? formatDate(latestMot.expiryDate)
                : 'Not available'}
            </small>
          </article>

          <article className="summary-card">
            <span>LATEST RECORDED MILEAGE</span>
            <strong>{latestMileage}</strong>
            <small>From returned MOT records</small>
          </article>

          <article className="summary-card">
            <span>SERVICE RECORDS</span>
            <strong>Not recorded</strong>
            <small>
              Service history is not currently stored in Motorwise
            </small>
          </article>
        </section>

        {/* FAULT ANALYSIS AND MAINTENANCE */}

        <section className="workspace-grid">

          {/* FAULT ANALYSIS */}

          <article
            className="panel fault-panel"
            id="fault-analysis"
          >
            <div className="panel-heading">
              <div>
                <span className="eyebrow">
                  MACHINE-LEARNING CLASSIFICATION
                </span>

                <h2>Fault analysis</h2>

                <p>
                  Enter an MOT defect description to see its most
                  likely fault-family classifications.
                </p>
              </div>

              <span className="panel-number">01</span>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="form-field">
                <label htmlFor="description">
                  MOT DEFECT DESCRIPTION
                </label>

                <textarea
                  id="description"
                  value={description}
                  onChange={handleDescriptionChange}
                  placeholder="e.g. Brake pads or linings excessively worn..."
                  maxLength={1000}
                  required
                />

                <div className="field-meta">
                  <span>
                    Use the wording from an MOT inspection where
                    possible.
                  </span>

                  <span>{description.length}/1000</span>
                </div>
              </div>

              <div className="form-field component-select">
                <label htmlFor="component">
                  VEHICLE COMPONENT
                </label>

                <select
                  id="component"
                  value={component}
                  onChange={(event) => {
                    setComponent(event.target.value)
                    setPrediction(null)
                    setError('')
                  }}
                >
                  {components.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>

                <small>
                  Select the relevant MOT inspection category.
                </small>
              </div>

              <div className="form-actions">
                <p>
                  ⓘ Results are classifications, not confirmed
                  mechanical diagnoses.
                </p>

                <button
                  className="primary-button"
                  type="submit"
                  disabled={loading}
                >
                  {loading ? 'Analysing...' : 'Analyse defect'}
                  <span aria-hidden="true">→</span>
                </button>
              </div>
            </form>

            {error && (
              <div className="error-box" role="alert">
                <strong>Analysis unsuccessful</strong>
                <span>{error}</span>
              </div>
            )}

            {/* PREDICTION RESULTS */}

            {prediction && (
              <div className="prediction-results">
                <div className="result-heading">
                  <div>
                    <span className="eyebrow">
                      MODEL ANALYSIS COMPLETE
                    </span>

                    <h3>Prediction results</h3>
                  </div>

                  <span className="result-pill">
                    RESULT AVAILABLE
                  </span>
                </div>

                <div className="top-prediction">
                  <span>TOP PREDICTED FAULT FAMILY</span>

                  <strong>
                    {prediction.predicted_fault_family}
                  </strong>

                  <b>
                    {(prediction.ranking_score * 100).toFixed(2)}%
                  </b>

                  <small>
                    Uncalibrated ranking score, not a fault probability.
                  </small>
                </div>

                <div className="alternatives">
                  <h4>Alternative classifications</h4>

                  {(prediction.alternative_predictions || []).map(
                    (item) => (
                      <div
                        className="alternative-row"
                        key={item.fault_family}
                      >
                        <span>{item.fault_family}</span>

                        <strong>
                          {(item.ranking_score * 100).toFixed(2)}%
                        </strong>
                      </div>
                    )
                  )}
                </div>

                <p className="score-explanation">
                  {prediction.score_explanation}
                </p>

                <p className="prediction-disclaimer">
                  {prediction.disclaimer}
                </p>
              </div>
            )}
          </article>

                    {/* DRIVER SYMPTOM ANALYSIS */}

          <article
            className="panel symptom-panel"
            id="symptom-analysis"
          >
            <div className="panel-heading">
              <div>
                <span className="eyebrow">
                  DRIVER-REPORTED SYMPTOMS
                </span>

                <h2>Symptom analysis</h2>

                <p>
                  Describe an issue with your vehicle to explore
                  possible fault categories.
                </p>
              </div>

              <span className="panel-number">02</span>
            </div>

            <form onSubmit={handleSymptomSubmit}>
              <div className="form-field">
                <label htmlFor="symptom-description">
                  DESCRIBE THE SYMPTOM
                </label>

                <textarea
                  id="symptom-description"
                  value={symptomDescription}
                  onChange={(event) => {
                    setSymptomDescription(event.target.value)
                    setSymptomPrediction(null)
                    setSymptomError('')
                  }}
                  placeholder="e.g. I hear a grinding noise when braking..."
                  maxLength={1000}
                  required
                />

                <div className="field-meta">
                  <span>
                    Include any noises, vibrations or changes in performance.
                  </span>

                  <span>{symptomDescription.length}/1000</span>
                </div>
              </div>

              <div className="form-field component-select">
                <label htmlFor="symptom-timing">
                  WHEN DOES IT HAPPEN?
                </label>

                <select
                  id="symptom-timing"
                  value={symptomTiming}
                  onChange={(event) => {
                    setSymptomTiming(event.target.value)
                    setSymptomPrediction(null)
                    setSymptomError('')
                  }}
                  required
                >
                  <option value="">Select when it happens</option>
                  <option value="Starting the vehicle">Starting the vehicle</option>
                  <option value="Idling">While idling</option>
                  <option value="Accelerating">When accelerating</option>
                  <option value="Braking">When braking</option>
                  <option value="Turning">When turning</option>
                  <option value="Driving at speed">When driving at speed</option>
                  <option value="All the time">All the time</option>
                  <option value="Other or intermittent">Other or intermittent</option>
                </select>
              </div>

              <div className="form-field component-select">
                <label htmlFor="symptom-severity">
                  HOW SEVERE IS THE ISSUE?
                </label>

                <select
                  id="symptom-severity"
                  value={symptomSeverity}
                  onChange={(event) => {
                    setSymptomSeverity(event.target.value)
                    setSymptomPrediction(null)
                    setSymptomError('')
                  }}
                >
                  <option value="Mild">Mild</option>
                  <option value="Moderate">Moderate</option>
                  <option value="Severe">Severe</option>
                </select>
              </div>

              {vehicle && (
                <p className="field-meta">
                  Vehicle context: {vehicle.make || 'Unknown make'} ·{' '}
                  {vehicle.registrationNumber || registration}
                </p>
              )}

              {!vehicle && (
                <p className="field-meta">
                  Add your vehicle registration above to include vehicle context.
                </p>
              )}

              <div className="form-actions">
                <p>
                  ⓘ Results will be potential fault categories, not confirmed diagnoses.
                </p>

                <button
                  className="primary-button"
                  type="submit"
                  disabled={symptomLoading}
                >
                  {symptomLoading ? 'Analysing...' : 'Analyse symptoms'}
                  <span aria-hidden="true">→</span>
                </button>
              </div>
            </form>

            {symptomError && (
              <div className="error-box" role="alert">
                <strong>Analysis unsuccessful</strong>
                <span>{symptomError}</span>
              </div>
            )}

            {symptomPrediction && (
              <div className="prediction-results">
                <div className="result-heading">
                  <h3>Symptom analysis results</h3>
                  <span className="result-pill">RESULT AVAILABLE</span>
                </div>

                {/* URGENCY GUIDANCE */}
                <div className="symptom-urgency">
                  <h4>Recommended next steps</h4>
                  <p>{symptomPrediction.urgency_guidance}</p>
                </div>

                {/* POTENTIAL FAULT CATEGORIES */}
                <div className="symptom-matches">
                  <h4>Potential fault categories</h4>

                  {symptomPrediction.matches?.length > 0 ? (
                    symptomPrediction.matches.map((match, index) => (
                      <div
                        className="symptom-match-card"
                        key={match.fault_category}
                      >
                        <div className="symptom-match-heading">
                          <strong>
                            {index + 1}. {match.fault_category}
                          </strong>

                          <span>Semantic match</span>
                        </div>

                        <div className="symptom-keywords">
                          <span>Reported symptom:</span>
                          <p>{match.matched_symptom}</p>
                        </div>

                        <div className="symptom-keywords">
                          <span>Closest reference description:</span>
                          <p>{match.matched_reference}</p>
                        </div>

                        <small className="score-explanation">
                          Similarity score: {match.similarity_score}
                          <br />
                          This score indicates textual similarity, not the probability
                          that a fault is present.
                        </small>
                      </div>
                    ))
                  ) : (
                    <p>
                      No sufficiently similar fault categories were identified.
                      Consider providing a more detailed description.
                    </p>
                  )}
                </div>

                {/* VEHICLE CONTEXT */}
                {symptomPrediction.vehicle && (
                  <div className="symptom-vehicle-context">
                    <h4>Vehicle context used</h4>

                    <p>
                      {symptomPrediction.vehicle.make || 'Unknown make'}
                      {' · '}
                      {symptomPrediction.vehicle.registration || 'Registration unavailable'}
                    </p>
                  </div>
                )}

                {/* DISCLAIMER */}
                <p className="prediction-disclaimer">
                  {symptomPrediction.disclaimer}
                </p>
              </div>
            )}
          </article>

          {/* MAINTENANCE */}

          <article
            className="panel maintenance-panel"
            id="maintenance"
          >
            <div className="panel-heading">
              <div>
                <span className="eyebrow">PREVENTATIVE CARE</span>

                <h2>Maintenance planner</h2>

                <p>
                  A place to organise upcoming servicing and
                  maintenance.
                </p>
              </div>

              <span className="panel-number">02</span>
            </div>

            <div className="maintenance-empty">
              <span className="plus-icon">+</span>

              <strong>No maintenance items yet</strong>

              <p>
                Motorwise does not currently save service dates or
                maintenance tasks. This section is ready for that
                feature to be added.
              </p>
            </div>

            <div className="maintenance-note">
              <strong>What can be added here?</strong>

              <ul>
                <li>Upcoming service dates and mileage targets</li>
                <li>Reminders for tyres, brakes, fluids and filters</li>
                <li>Your own completed maintenance records</li>
              </ul>
            </div>
          </article>
        </section>

                {/* MILEAGE HISTORY */}

        <section className="panel mileage-panel" id="mileage-history">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">DVSA ODOMETER RECORDS</span>
              <h2>Mileage history</h2>
              <p>
                Track recorded mileage across historical MOT inspections.
              </p>
            </div>
          </div>

          {!motHistory && (
            <div className="empty-message">
              Retrieve your vehicle's MOT history to view its mileage
              progression.
            </div>
          )}

          {motHistory && mileageHistory.length < 2 && (
            <div className="empty-message">
              At least two MOT mileage readings are needed to display
              a mileage trend.
            </div>
          )}

          {mileageChartPoints.length >= 2 && (
            <>
              <div className="mileage-chart">
                <div className="mileage-chart-summary">
                  <div>
                    <span>EARLIEST RECORDED MILEAGE</span>
                    <strong>
                      {mileageChartPoints[0].mileage.toLocaleString('en-GB')}
                      {' '}
                      {mileageHistory[0]?.odometerUnit || 'Unit unavailable'}
                    </strong>
                  </div>

                  <div>
                    <span>LATEST RECORDED MILEAGE</span>
                    <strong>
                      {mileageChartPoints[
                        mileageChartPoints.length - 1
                      ].mileage.toLocaleString('en-GB')}
                      {' '}
                      {mileageHistory[mileageHistory.length - 1]?.odometerUnit || 'Unit unavailable'}
                    </strong>
                  </div>
                </div>

                <svg
                  className="mileage-chart-svg"
                  viewBox="0 0 600 165"
                  role="img"
                  aria-label="Mileage recorded at historical MOT tests"
                >
                  {[30, 80, 130].map((y) => (
                    <line
                      key={y}
                      x1="30"
                      y1={y}
                      x2="570"
                      y2={y}
                      className="chart-grid-line"
                    />
                  ))}

                  <polyline
                    points={mileageChartPoints
                      .map((point) => `${point.x},${point.y}`)
                      .join(' ')}
                    className="mileage-line"
                  />

                  {mileageChartPoints.map((point, index) => (
                    <circle
                      key={`${point.date}-${index}`}
                      cx={point.x}
                      cy={point.y}
                      r="5"
                      className="mileage-point"
                    >
                      <title>
                        {formatDate(point.date)}: {point.mileage.toLocaleString('en-GB')}
                      </title>
                    </circle>
                  ))}
                </svg>

                <div className="mileage-chart-dates">
                  <span>
                    {formatDate(mileageChartPoints[0].date)}
                  </span>
                  <span>
                    {formatDate(
                      mileageChartPoints[
                        mileageChartPoints.length - 1
                      ].date
                    )}
                  </span>
                </div>
              </div>

              <div className="mileage-records">
                <h3>Recorded mileage</h3>

                {mileageHistory.map((test, index) => (
                  <div
                    className="mileage-record-row"
                    key={test.motTestNumber || `${test.completedDate}-${index}`}
                  >
                    <span>{formatDate(test.completedDate)}</span>
                    <strong>
                      {Number(test.odometerValue).toLocaleString('en-GB')}
                      {' '}
                      {test.odometerUnit || 'miles'}
                    </strong>
                  </div>
                ))}
              </div>
            </>
          )}

          <p className="history-disclaimer">
            Mileage readings are taken from historical MOT inspections.
            They are not live vehicle mileage readings.
          </p>
        </section>

        {/* MOT HISTORY */}

        <section className="panel mot-panel" id="mot-history">
          <div className="panel-heading mot-panel-heading">
            <div>
              <span className="eyebrow">DVSA VEHICLE RECORD</span>

              <h2>MOT history</h2>

              <p>
                Review historical test results, mileage and recorded
                defects.
              </p>
            </div>

            <button
              className="secondary-button"
              type="button"
              onClick={handleMotHistoryLookup}
              disabled={!vehicle || motHistoryLoading}
            >
              {motHistoryLoading
                ? 'Retrieving...'
                : 'Retrieve MOT history'}

              <span aria-hidden="true">→</span>
            </button>
          </div>

          {!vehicle && (
            <div className="empty-message">
              Find a vehicle using its registration above to retrieve
              its MOT history.
            </div>
          )}

          {motHistoryError && (
            <div className="error-box" role="alert">
              <strong>MOT history unavailable</strong>
              <span>{motHistoryError}</span>
            </div>
          )}

          {motHistory && (
            <>
              {motTests.length > 0 ? (
                <div className="mot-timeline">
                  {motTests.map((test, index) => (
                    <article
                      className="mot-record"
                      key={
                        test.motTestNumber ||
                        `${test.completedDate}-${index}`
                      }
                    >
                      <div className="timeline-marker" />

                      <div className="mot-record-content">
                        <div className="mot-record-top">
                          <div>
                            <strong>
                              {formatDate(test.completedDate)}
                            </strong>

                            <span>
                              {test.motTestNumber || 'MOT test record'}
                            </span>
                          </div>

                          <span
                            className={`mot-result ${getMotResultClass(test.testResult)}`}
                          >
                            {test.testResult || 'Unknown'}
                          </span>
                        </div>

                        <div className="mot-record-meta">
                          <div>
                            <span>MILEAGE</span>

                            <strong>
                              {test.odometerValue
                                ? `${Number(test.odometerValue).toLocaleString('en-GB')} ${test.odometerUnit || ''}`
                                : 'Not recorded'}
                            </strong>
                          </div>

                          <div>
                            <span>EXPIRY DATE</span>

                            <strong>
                              {formatDate(test.expiryDate)}
                            </strong>
                          </div>
                        </div>

                        {test.defects?.length > 0 ? (
                          <div className="mot-defects">
                            <strong>
                              Recorded defects and advisories
                            </strong>

                            {test.defects.map((defect, defectIndex) => (
                              <div
                                className="mot-defect"
                                key={`${defect.text}-${defectIndex}`}
                              >
                                <div>
                                  <span className="defect-type">
                                    {defect.type || 'UNCLASSIFIED'}
                                  </span>

                                  {defect.dangerous && (
                                    <span className="dangerous-tag">
                                      DANGEROUS
                                    </span>
                                  )}
                                </div>

                                <p>{defect.text}</p>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <p className="no-defects">
                            No defects were recorded for this test.
                          </p>
                        )}
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <div className="empty-message">
                  No historical MOT test records were returned for
                  this vehicle.
                </div>
              )}

              <p className="history-disclaimer">
                Historical MOT records describe inspection findings at
                the time of testing. They do not confirm whether
                defects were subsequently repaired or whether they
                remain present.
              </p>
            </>
          )}
        </section>

        {/* VEHICLE DETAILS */}

        <section
          className="vehicle-detail-panel panel"
          aria-label="Retrieved vehicle information"
        >
          <div className="panel-heading">
            <div>
              <span className="eyebrow">DVLA & DVSA VEHICLE ENQUIRY</span>

              <h2>Vehicle details</h2>

              <p>
                Official information returned for the registration
                you searched.
              </p>
            </div>
          </div>

          {vehicle ? (
            <div className="detail-grid">
              <div>
                <span>MAKE</span>
                <strong>{vehicle.make || 'Not available'}</strong>
              </div>

              <div>
                <span>MODEL</span>
                <strong>{(motHistoryMatchesVehicle ? motHistory?.model : null) || 'Not available'}</strong>
              </div>

              <div>
                <span>YEAR OF MANUFACTURE</span>
                <strong>
                  {vehicle.yearOfManufacture || 'Not available'}
                </strong>
              </div>

              <div>
                <span>REGISTRATION</span>
                <strong>
                  {vehicle.registrationNumber || registration}
                </strong>
              </div>

              <div>
                <span>FUEL TYPE</span>
                <strong>{vehicle.fuelType || 'Not available'}</strong>
              </div>

              <div>
                <span>COLOUR</span>
                <strong>{vehicle.colour || 'Not available'}</strong>
              </div>

              <div>
                <span>ENGINE CAPACITY</span>
                <strong>
                  {vehicle.engineCapacity
                    ? `${Number(vehicle.engineCapacity).toLocaleString('en-GB')} cc`
                    : 'Not available'}
                </strong>
              </div>

              <div>
                <span>TAX STATUS</span>
                <strong>{vehicle.taxStatus || 'Not available'}</strong>
              </div>

              <div>
                <span>MOT STATUS</span>
                <strong>{vehicle.motStatus || 'Not available'}</strong>
              </div>
            </div>
          ) : (
            <div className="empty-message">
              Vehicle details will appear here after a successful
              DVLA lookup.
            </div>
          )}
        </section>

        {/* FOOTER */}

        <footer className="site-footer">
          <span>© 2026 Motorwise · Vehicle intelligence</span>

          <span>
            For guidance only · Not a substitute for professional
            inspection
          </span>
        </footer>
      </main>
    </div>
  )
}

export default App
