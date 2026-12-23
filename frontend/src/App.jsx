
import { useState } from 'react'
import './App.css'

const components = [
  'Brakes',
  'Suspension',
  'Tyres',
  'Lighting',
  'Steering',
  'Visibility',
]

function App() {
  const [activePage, setActivePage] = useState('Dashboard')

  // MOT prediction state
  const [description, setDescription] = useState('')
  const [component, setComponent] = useState('Brakes')
  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')

  // DVLA vehicle lookup state
  const [registration, setRegistration] = useState('')
  const [vehicleLoading, setVehicleLoading] = useState(false)
  const [vehicle, setVehicle] = useState(null)
  const [vehicleError, setVehicleError] = useState('')

    // DVSA MOT history state
  const [motHistory, setMotHistory] = useState(null)
  const [motHistoryLoading, setMotHistoryLoading] = useState(false)
  const [motHistoryError, setMotHistoryError] = useState('')

  // ==========================================================
  // MOT DEFECT PREDICTION
  // ==========================================================

  async function handleSubmit(event) {
    event.preventDefault()

    setLoading(true)
    setPrediction(null)
    setError('')

    try {
      const response = await fetch(
        'http://127.0.0.1:8000/api/v1/mot/predict',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            description,
            component_category: component,
          }),
        }
      )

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

  // ==========================================================
  // DVLA VEHICLE LOOKUP
  // ==========================================================

  async function handleVehicleLookup(event) {
    event.preventDefault()

    setVehicleLoading(true)
    setVehicle(null)
    setVehicleError('')

    try {
      const response = await fetch(
        'http://127.0.0.1:8000/api/v1/vehicles/lookup',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            registration: registration.trim().toUpperCase(),
          }),
        }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'Unable to retrieve vehicle information.'
        )
      }

      setVehicle(data)
      setRegistration(data.registrationNumber || registration.toUpperCase())
    } catch (err) {
      setVehicleError(
        err.message || 'Unable to connect to the DVLA service.'
      )
    } finally {
      setVehicleLoading(false)
    }
  }

    // ==========================================================
  // DVSA MOT HISTORY LOOKUP
  // ==========================================================

  async function handleMotHistoryLookup() {
    if (!vehicle) return

    setMotHistoryLoading(true)
    setMotHistory(null)
    setMotHistoryError('')

    try {
      const response = await fetch(
        'http://127.0.0.1:8000/api/v1/vehicles/mot-history',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            registration: (
              vehicle.registrationNumber || registration
            ).trim().toUpperCase(),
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
    } catch (err) {
      setMotHistoryError(
        err.message || 'Unable to connect to the DVSA MOT history service.'
      )
    } finally {
      setMotHistoryLoading(false)
    }
  }

  function handleRegistrationChange(event) {
    setRegistration(event.target.value.toUpperCase())
    setVehicle(null)
    setVehicleError('')
  }

  // ==========================================================
  // DASHBOARD
  // ==========================================================

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="#dashboard"
          onClick={() => setActivePage('Dashboard')}
        >
          <span className="brand-mark">V</span>
          <span>
            <strong>Motorwise</strong>
            <small>VEHICLE INTELLIGENCE</small>
          </span>
        </a>

        <div className="nav-section">
          <span className="nav-label">WORKSPACE</span>

          {[
            ['Dashboard', '⌂'],
            ['Fault analysis', '⌕'],
            ['My vehicles', '▤'],
            ['Maintenance', '◷'],
          ].map(([label, icon]) => (
            <button
              className={`nav-link ${activePage === label ? 'active' : ''}`}
              key={label}
              onClick={() => setActivePage(label)}
            >
              <span className="nav-icon">{icon}</span>
              {label}
              {label === 'Fault analysis' && (
                <span className="nav-indicator" />
              )}
            </button>
          ))}
        </div>

        <div className="sidebar-bottom">
          <div className="help-card">
            <span className="help-icon">?</span>
            <strong>Need some help?</strong>
            <p>
              Learn how to get the most from your vehicle insights.
            </p>
            <button onClick={() => setActivePage('Help')}>
              View guidance <span>→</span>
            </button>
          </div>

          <div className="profile">
            <div className="avatar">AM</div>
            <div className="profile-info">
              <strong>My account</strong>
              <span>Vehicle owner</span>
            </div>
            <span className="profile-menu">···</span>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> <strong>{activePage}</strong>
          </div>

          <div className="topbar-right">
            <span className="system-status">
              <span /> SYSTEM ONLINE
            </span>
            <button
              className="notification-button"
              aria-label="Notifications"
            >
              ♧
            </button>
            <div className="top-avatar">AM</div>
          </div>
        </header>

        <div className="page-content">
          <section className="welcome-section">
            <div>
              <span className="eyebrow">
                YOUR VEHICLE, UNDERSTOOD
              </span>
              <h1>
                {activePage === 'Dashboard'
                  ? 'Good to see you.'
                  : activePage}
              </h1>
              <p className="welcome-text">
                Understand your vehicle's condition and make more
                informed maintenance decisions.
              </p>
            </div>

            <div className="date-label">
              <span className="date-icon">◷</span>
              VEHICLE HEALTH OVERVIEW
            </div>
          </section>

          <section className="overview-grid">
            {/* VEHICLE OVERVIEW */}

            <article className="vehicle-card">
              <div className="vehicle-card-top">
                <div>
                  <span className="card-overline">YOUR VEHICLE</span>
                  <h2>Vehicle overview</h2>
                </div>

                <span className="vehicle-tag">
                  {vehicle ? 'VEHICLE CONNECTED' : 'NO VEHICLE ADDED'}
                </span>
              </div>

              <div className="vehicle-visual">
                <div
                  className="car-placeholder"
                  aria-hidden="true"
                >
                  <svg viewBox="0 0 420 150">
                    <path d="M48 99 L62 69 Q68 57 88 53 L143 42 L178 17 Q188 10 208 10 L275 10 Q291 10 302 25 L335 61 L365 69 Q378 73 381 87 L385 112 L366 120 L53 120 L35 111 L38 99 Z" />
                    <path
                      className="car-window"
                      d="M153 44 L184 21 Q190 17 205 17 L270 17 Q282 17 291 29 L318 61 L147 61 Z"
                    />
                    <path
                      className="car-window"
                      d="M126 49 L86 59 Q77 62 72 76 L142 76 Z"
                    />
                    <path
                      className="car-detail"
                      d="M43 94 L78 94 M338 94 L382 94 M145 77 L145 116 M323 77 L323 116"
                    />
                    <circle cx="105" cy="116" r="22" />
                    <circle cx="105" cy="116" r="9" />
                    <circle cx="327" cy="116" r="22" />
                    <circle cx="327" cy="116" r="9" />
                  </svg>
                </div>
              </div>

              {/* VEHICLE INFORMATION */}

              {vehicle ? (
                <div className="vehicle-details">
                  <div>
                    <span>MAKE</span>
                    <strong>{vehicle.make || 'Not available'}</strong>
                  </div>

                  <div>
                    <span>REGISTRATION</span>
                    <strong>{vehicle.registrationNumber || registration}</strong>
                  </div>

                  <div>
                    <span>YEAR</span>
                    <strong>
                      {vehicle.yearOfManufacture || 'Not available'}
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
                        ? `${vehicle.engineCapacity.toLocaleString()} cc`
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
                <div className="vehicle-details">
                  <div>
                    <span>MAKE & MODEL</span>
                    <strong>Not added yet</strong>
                  </div>

                  <div>
                    <span>REGISTRATION</span>
                    <strong>— — —</strong>
                  </div>

                  <div>
                    <span>CURRENT MILEAGE</span>
                    <strong>Not provided</strong>
                  </div>
                </div>
              )}

              {/* REGISTRATION LOOKUP FORM */}

              <form
                className="vehicle-lookup-form"
                onSubmit={handleVehicleLookup}
              >
                <label htmlFor="registration">
                  VEHICLE REGISTRATION
                </label>

                <div className="vehicle-lookup-input">
                  <input
                    id="registration"
                    type="text"
                    value={registration}
                    onChange={handleRegistrationChange}
                    placeholder="e.g. AB12 CDE"
                    maxLength={10}
                    required
                  />

                  <button
                    type="submit"
                    disabled={vehicleLoading}
                  >
                    {vehicleLoading ? 'Searching...' : 'Find vehicle'}
                    <span>{vehicleLoading ? '◷' : '→'}</span>
                  </button>
                </div>

                <span className="field-hint">
                  Enter your UK registration to retrieve vehicle details.
                </span>
              </form>

              {vehicleError && (
                <div className="form-error" role="alert">
                  <strong>Vehicle lookup unsuccessful</strong>
                  <span>{vehicleError}</span>
                </div>
              )}

              {vehicle && (
                <div className="vehicle-success" role="status">
                  <strong>Vehicle successfully retrieved</strong>
                  <span>
                    Vehicle information supplied by the DVLA.
                  </span>
                </div>
              )}

              {vehicle && (
                <div className="mot-history-action">
                  <button
                    type="button"
                    className="insight-action"
                    onClick={handleMotHistoryLookup}
                    disabled={motHistoryLoading}
                  >
                    {motHistoryLoading
                      ? 'Retrieving MOT history...'
                      : 'View MOT history'}
                    <span>{motHistoryLoading ? '◷' : '→'}</span>
                  </button>
                </div>
              )}

              <button
                className="text-action"
                onClick={() => {
                  setVehicle(null)
                  setRegistration('')
                  setVehicleError('')
                }}
              >
                {vehicle ? 'Remove vehicle' : 'Clear vehicle lookup'}
                <span>→</span>
              </button>
                            {/* MOT HISTORY RESULTS */}

              {motHistoryError && (
                <div className="form-error" role="alert">
                  <strong>MOT history unavailable</strong>
                  <span>{motHistoryError}</span>
                </div>
              )}

              {motHistory && (
                <div className="mot-history-section">
                  <div className="mot-history-heading">
                    <div>
                      <span className="card-overline">
                        DVSA VEHICLE RECORD
                      </span>
                      <h3>MOT history</h3>
                    </div>

                    <span className="result-tag">
                      {motHistory.motTests?.length || 0} RECORDS
                    </span>
                  </div>

                  {motHistory.motTests?.length > 0 ? (
                    <div className="mot-history-list">
                      {motHistory.motTests.map((test, index) => (
                        <div
                          className="mot-test-card"
                          key={test.motTestNumber || `${test.completedDate}-${index}`}
                        >
                          <div className="mot-test-header">
                            <strong>
                              {test.completedDate || 'Date unavailable'}
                            </strong>

                            <span
                              className={`mot-result ${
                                test.testResult?.toLowerCase() === 'passed'
                                  ? 'passed'
                                  : 'failed'
                              }`}
                            >
                              {test.testResult || 'Unknown'}
                            </span>
                          </div>

                          <div className="mot-test-details">
                            <div>
                              <span>MILEAGE</span>
                              <strong>
                                {test.odometerValue
                                  ? `${Number(test.odometerValue).toLocaleString()} ${test.odometerUnit || ''}`
                                  : 'Not recorded'}
                              </strong>
                            </div>

                            <div>
                              <span>EXPIRY DATE</span>
                              <strong>
                                {test.expiryDate || 'Not available'}
                              </strong>
                            </div>
                          </div>

                          {test.defects?.length > 0 && (
                            <div className="mot-defects">
                              <strong>Recorded defects and advisories</strong>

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
                          )}

                          {(!test.defects || test.defects.length === 0) && (
                            <p className="no-defects">
                              No defects were recorded for this test.
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="no-defects">
                      No historical MOT test records were returned for this vehicle.
                    </p>
                  )}

                  <p className="mot-history-disclaimer">
                    Historical MOT records show inspection findings at the
                    time of testing. They do not confirm whether defects were
                    subsequently repaired or whether they remain present.
                  </p>
                </div>
              )}
            </article>

            {/* MAINTENANCE INSIGHT */}

            <article className="insight-card">
              <div className="insight-heading">
                <div>
                  <span className="card-overline">
                    YOUR MAINTENANCE
                  </span>
                  <h2>Stay ahead of issues</h2>
                </div>
                <span className="insight-icon">✳</span>
              </div>

              <p>
                Small problems can become expensive repairs.
                Understand potential defects and keep track of your
                vehicle's maintenance.
              </p>

              <div className="insight-divider" />

              <div className="insight-stat">
                <span>AI-ASSISTED INSIGHTS</span>
                <strong>Evidence-led guidance</strong>
              </div>

              <button
                className="insight-action"
                onClick={() => setActivePage('Fault analysis')}
              >
                Analyse a defect <span>→</span>
              </button>
            </article>
          </section>

          {/* MOT FAULT ANALYSIS */}

          <section className="analysis-section">
            <div className="section-heading">
              <div>
                <span className="eyebrow">
                  AI-ASSISTED DIAGNOSTICS
                </span>
                <h2>Fault analysis</h2>
                <p>
                  Describe an MOT defect to explore its likely
                  classification.
                </p>
              </div>

              <span className="beta-tag">MODEL PREVIEW</span>
            </div>

            <div className="analysis-card">
              <form onSubmit={handleSubmit}>
                <div className="form-grid">
                  <div className="form-field description-field">
                    <label htmlFor="description">
                      DEFECT DESCRIPTION
                    </label>

                    <textarea
                      id="description"
                      value={description}
                      onChange={handleDescriptionChange}
                      placeholder="e.g. Brake pads or linings excessively worn..."
                      maxLength={1000}
                      required
                    />

                    <span className="field-hint">
                      Enter the defect description recorded on an MOT
                      inspection.
                      <span>{description.length}/1000</span>
                    </span>
                  </div>

                  <div className="form-field component-field">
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

                    <span className="field-hint">
                      Select the relevant MOT inspection category.
                    </span>
                  </div>
                </div>

                <div className="form-footer">
                  <p>
                    <span className="info-icon">i</span>
                    Results are classifications, not confirmed
                    mechanical diagnoses.
                  </p>

                  <button
                    className="analyse-button"
                    type="submit"
                    disabled={loading}
                  >
                    {loading ? 'Analysing...' : 'Analyse defect'}
                    <span>{loading ? '◷' : '→'}</span>
                  </button>
                </div>
              </form>

              {error && (
                <div className="form-error" role="alert">
                  <strong>Analysis unsuccessful</strong>
                  <span>{error}</span>
                </div>
              )}

              {prediction && (
                <div className="prediction-results">
                  <div className="prediction-heading">
                    <div>
                      <span className="card-overline">
                        MODEL ANALYSIS COMPLETE
                      </span>
                      <h3>Prediction results</h3>
                    </div>

                    <span className="result-tag">
                      RESULT AVAILABLE
                    </span>
                  </div>

                  <div className="top-prediction">
                    <span className="result-label">
                      TOP PREDICTED FAULT FAMILY
                    </span>

                    <h4>{prediction.predicted_fault_family}</h4>

                    <strong>
                      {(prediction.ranking_score * 100).toFixed(2)}%
                    </strong>

                    <span className="score-note">
                      Uncalibrated ranking score, not a fault
                      probability.
                    </span>
                  </div>

                  <div className="alternatives">
                    <h4>Alternative classifications</h4>

                    {prediction.alternative_predictions.map((item) => (
                      <div
                        className="alternative-row"
                        key={item.fault_family}
                      >
                        <span>{item.fault_family}</span>
                        <strong>
                          {(item.ranking_score * 100).toFixed(2)}%
                        </strong>
                      </div>
                    ))}
                  </div>

                  <p className="score-explanation">
                    {prediction.score_explanation}
                  </p>

                  <p className="prediction-disclaimer">
                    {prediction.disclaimer}
                  </p>
                </div>
              )}
            </div>
          </section>

          {/* INFORMATION CARDS */}

          <section className="bottom-grid">
            <article className="bottom-card">
              <div className="bottom-card-heading">
                <div>
                  <span className="card-overline">HOW IT WORKS</span>
                  <h3>From defect to insight</h3>
                </div>
                <span className="small-arrow">↗</span>
              </div>

              <div className="steps">
                <div className="step">
                  <span>01</span>
                  <div>
                    <strong>Describe</strong>
                    <p>Enter the MOT defect information.</p>
                  </div>
                </div>

                <div className="step">
                  <span>02</span>
                  <div>
                    <strong>Analyse</strong>
                    <p>Machine learning classifies the description.</p>
                  </div>
                </div>

                <div className="step">
                  <span>03</span>
                  <div>
                    <strong>Understand</strong>
                    <p>Review ranked classifications and guidance.</p>
                  </div>
                </div>
              </div>
            </article>

            <article className="bottom-card data-card">
              <span className="card-overline">
                BUILT ON VEHICLE DATA
              </span>
              <h3>Evidence over guesswork.</h3>
              <p>
                Designed around historical UK MOT inspection data,
                with transparent limitations and an emphasis on
                responsible vehicle guidance.
              </p>
              <span className="data-source">
                UK MOT HISTORY DATA
              </span>
            </article>
          </section>

          <footer className="footer">
            <span>© 2026 Motorwise · Vehicle intelligence</span>
            <span>
              For guidance only · Not a substitute for professional
              inspection
            </span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
