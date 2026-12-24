import { useMemo, useState } from 'react'
import './App.css'

const EMPTY_MOT_TESTS = []

const components = ['Brakes', 'Suspension', 'Tyres', 'Lighting', 'Steering', 'Visibility']

function formatDate(value) {
  if (!value) return 'Not available'
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}

function App() {
  const [activePage, setActivePage] = useState('Dashboard')
  const [description, setDescription] = useState('')
  const [component, setComponent] = useState('Brakes')
  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState('')

  const [registration, setRegistration] = useState('')
  const [vehicleLoading, setVehicleLoading] = useState(false)
  const [vehicle, setVehicle] = useState(null)
  const [vehicleError, setVehicleError] = useState('')

  const [motHistory, setMotHistory] = useState(null)
  const [motHistoryLoading, setMotHistoryLoading] = useState(false)
  const [motHistoryError, setMotHistoryError] = useState('')

  const motTests = motHistory?.motTests ?? EMPTY_MOT_TESTS
  const latestMot = motTests[0] || null
  const motCount = motTests.length

  const latestMileage = useMemo(() => {
    const withMileage = motTests.find((test) => test.odometerValue)
    return withMileage
      ? `${Number(withMileage.odometerValue).toLocaleString('en-GB')} ${withMileage.odometerUnit || 'miles'}`
      : 'Not recorded'
  }, [motTests])

  async function handleSubmit(event) {
    event.preventDefault()
    setLoading(true)
    setPrediction(null)
    setError('')
    try {
      const response = await fetch('http://127.0.0.1:8000/api/v1/mot/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ description, component_category: component }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to analyse this defect.')
      setPrediction(data)
    } catch (err) {
      setError(err.message || 'Unable to connect to the prediction service.')
    } finally {
      setLoading(false)
    }
  }

  async function handleVehicleLookup(event) {
    event.preventDefault()
    setVehicleLoading(true)
    setVehicle(null)
    setVehicleError('')
    setMotHistory(null)
    setMotHistoryError('')
    try {
      const response = await fetch('http://127.0.0.1:8000/api/v1/vehicles/lookup', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ registration: registration.trim().toUpperCase() }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to retrieve vehicle information.')
      setVehicle(data)
      setRegistration(data.registrationNumber || registration.trim().toUpperCase())
    } catch (err) {
      setVehicleError(err.message || 'Unable to connect to the DVLA service.')
    } finally {
      setVehicleLoading(false)
    }
  }

  async function handleMotHistoryLookup() {
    if (!vehicle) return
    setMotHistoryLoading(true)
    setMotHistory(null)
    setMotHistoryError('')
    try {
      const response = await fetch('http://127.0.0.1:8000/api/v1/vehicles/mot-history', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          registration: (vehicle.registrationNumber || registration).trim().toUpperCase(),
        }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Unable to retrieve MOT history.')
      setMotHistory(data)
      document.getElementById('mot-history')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    } catch (err) {
      setMotHistoryError(err.message || 'Unable to connect to the DVSA MOT history service.')
    } finally {
      setMotHistoryLoading(false)
    }
  }


  function goToSection(page, sectionId) {
    setActivePage(page)
    if (sectionId) {
      window.setTimeout(() => {
        document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }, 0)
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="#dashboard" onClick={() => goToSection('Dashboard')}>
          <span className="brand-mark">M</span>
          <span className="brand-name">motorwise</span>
        </a>
        <nav className="main-nav" aria-label="Main navigation">
          {[
            ['Dashboard', 'dashboard'],
            ['Fault analysis', 'fault-analysis'],
            ['My vehicles', 'vehicle-overview'],
            ['MOT history', 'mot-history'],
            ['Maintenance', 'maintenance'],
          ].map(([label, target]) => (
            <button
              key={label}
              className={`nav-link ${activePage === label ? 'active' : ''}`}
              onClick={() => goToSection(label, target)}
            >
              {label}
            </button>
          ))}
        </nav>
        <div className="header-account">
          <span className="online-dot" />
          <span className="online-label">Services online</span>
          <span className="account-avatar">AM</span>
        </div>
      </header>

      <main className="page-content" id="dashboard">
        <section className="page-intro">
          <div>
            <p className="eyebrow">VEHICLE OWNERSHIP, MADE CLEARER</p>
            <h1>Your vehicle dashboard</h1>
            <p className="intro-copy">Keep track of vehicle information, MOT history and potential maintenance needs.</p>
          </div>
          <span className="updated-label">LIVE VEHICLE DATA WHEN AVAILABLE</span>
        </section>

        <section className="vehicle-banner" id="vehicle-overview">
          <div className="banner-copy">
            <p className="banner-kicker">YOUR VEHICLE</p>
            <h2>{vehicle ? `${vehicle.make || 'Vehicle'}${vehicle.yearOfManufacture ? ` · ${vehicle.yearOfManufacture}` : ''}` : 'Start with your vehicle'}</h2>
            <p>{vehicle ? 'Vehicle details retrieved from the DVLA vehicle enquiry service.' : 'Enter your registration to retrieve the official vehicle details.'}</p>
            <form className="registration-form" onSubmit={handleVehicleLookup}>
              <label className="sr-only" htmlFor="registration">Vehicle registration</label>
              <input
                id="registration"
                type="text"
                value={registration}
                onChange={(event) => {
                  setRegistration(event.target.value.toUpperCase())
                  setVehicle(null)
                  setMotHistory(null)
                  setVehicleError('')
                  setMotHistoryError('')
                }}
                placeholder="e.g. AB12 CDE"
                maxLength={10}
                required
              />
              <button type="submit" disabled={vehicleLoading}>
                {vehicleLoading ? 'Searching…' : 'Find vehicle'}
                <span aria-hidden="true">→</span>
              </button>
            </form>
            {vehicleError && <p className="banner-error" role="alert">{vehicleError}</p>}
            {vehicle && <p className="banner-success" role="status">Vehicle successfully retrieved from the DVLA.</p>}
          </div>
          <div className="banner-vehicle-art" aria-hidden="true">
            <svg viewBox="0 0 500 220" role="img">
              <path d="M52 143 76 103q8-16 31-22l82-19 48-43q13-11 34-11h89q22 0 37 18l43 53 29 10q20 7 25 27l8 39-25 15H59l-19-13z" />
              <path className="car-glass" d="m197 66 45-40q8-7 25-7h88q15 0 25 13l34 42H194z" />
              <path className="car-glass" d="m177 70-65 16q-14 4-20 20h83z" />
              <path className="car-line" d="M45 130h67m274 0h70M180 75v82m225-82v82" />
              <circle cx="139" cy="158" r="31" /><circle cx="139" cy="158" r="13" />
              <circle cx="400" cy="158" r="31" /><circle cx="400" cy="158" r="13" />
            </svg>
          </div>
        </section>

        <section className="summary-grid" aria-label="Vehicle summary">
          <article className="summary-card">
            <span className="summary-label">MOT STATUS</span>
            <strong>{vehicle?.motStatus || 'Not available'}</strong>
            <span className="summary-note">{vehicle ? 'DVLA vehicle record' : 'Add a vehicle to view status'}</span>
          </article>
          <article className="summary-card">
            <span className="summary-label">LAST MOT</span>
            <strong>{latestMot?.completedDate ? formatDate(latestMot.completedDate) : 'Not retrieved'}</strong>
            <span className="summary-note">{latestMot?.testResult || 'Retrieve MOT history to view'}</span>
          </article>
          <article className="summary-card">
            <span className="summary-label">LATEST RECORDED MILEAGE</span>
            <strong>{motHistory ? latestMileage : 'Not available'}</strong>
            <span className="summary-note">From returned MOT records</span>
          </article>
          <article className="summary-card">
            <span className="summary-label">SERVICE RECORDS</span>
            <strong>Not added</strong>
            <span className="summary-note">No service history recorded in Motorwise</span>
          </article>
        </section>

        <section className="workspace-grid">
          <article className="panel fault-panel" id="fault-analysis">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">MACHINE-LEARNING CLASSIFICATION</p>
                <h2>Fault analysis</h2>
                <p className="panel-description">Enter an MOT defect description to see its most likely fault-family classifications.</p>
              </div>
              <span className="panel-icon">01</span>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="form-field">
                <label htmlFor="description">MOT DEFECT DESCRIPTION</label>
                <textarea
                  id="description"
                  value={description}
                  onChange={(event) => {
                    setDescription(event.target.value)
                    setPrediction(null)
                    setError('')
                  }}
                  placeholder="e.g. Brake pads or linings excessively worn…"
                  maxLength={1000}
                  required
                />
                <span className="field-hint"><span>Use the wording from an MOT inspection where possible.</span><span>{description.length}/1000</span></span>
              </div>
              <div className="form-field component-field">
                <label htmlFor="component">VEHICLE COMPONENT</label>
                <select
                  id="component"
                  value={component}
                  onChange={(event) => {
                    setComponent(event.target.value)
                    setPrediction(null)
                    setError('')
                  }}
                >
                  {components.map((item) => <option key={item} value={item}>{item}</option>)}
                </select>
              </div>
              <div className="form-actions">
                <p>ⓘ This model classifies historical MOT defect descriptions; it does not provide a confirmed mechanical diagnosis.</p>
                <button className="primary-button" type="submit" disabled={loading}>
                  {loading ? 'Analysing…' : 'Analyse defect'} <span>→</span>
                </button>
              </div>
            </form>

            {error && <div className="message error-message" role="alert"><strong>Analysis unsuccessful</strong><span>{error}</span></div>}
            {prediction && (
              <div className="prediction-results">
                <div className="prediction-topline">
                  <div><p className="eyebrow">MODEL RESULT</p><h3>{prediction.predicted_fault_family}</h3></div>
                  <strong>{(prediction.ranking_score * 100).toFixed(2)}%</strong>
                </div>
                <p className="score-note">Uncalibrated ranking score, not a fault probability.</p>
                <h4>Alternative classifications</h4>
                {(prediction.alternative_predictions || []).map((item) => (
                  <div className="alternative-row" key={item.fault_family}>
                    <span>{item.fault_family}</span><strong>{(item.ranking_score * 100).toFixed(2)}%</strong>
                  </div>
                ))}
                {prediction.score_explanation && <p className="result-explanation">{prediction.score_explanation}</p>}
                {prediction.disclaimer && <p className="result-disclaimer">{prediction.disclaimer}</p>}
              </div>
            )}
          </article>

          <article className="panel maintenance-panel" id="maintenance">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">PREVENTATIVE CARE</p>
                <h2>Maintenance planner</h2>
                <p className="panel-description">A place to organise upcoming servicing and maintenance.</p>
              </div>
              <span className="panel-icon">02</span>
            </div>
            <div className="maintenance-empty">
              <span className="maintenance-symbol">＋</span>
              <h3>No maintenance items yet</h3>
              <p>Service dates and maintenance tasks have not been added. Once records are available, they can be used to help plan future maintenance.</p>
              <span className="empty-status">AWAITING SERVICE HISTORY</span>
            </div>
            <div className="maintenance-footnote">
              <strong>Next service</strong>
              <span>Not calculated — service interval and last service details are not recorded.</span>
            </div>
          </article>
        </section>

        <section className="panel mot-panel" id="mot-history">
          <div className="panel-heading mot-heading">
            <div>
              <p className="eyebrow">OFFICIAL TEST RECORDS</p>
              <h2>MOT history</h2>
              <p className="panel-description">Review historical test results, mileage and recorded defects.</p>
            </div>
            <button
              className="secondary-button"
              type="button"
              onClick={handleMotHistoryLookup}
              disabled={!vehicle || motHistoryLoading}
            >
              {motHistoryLoading ? 'Retrieving…' : 'Refresh MOT history'} <span>↻</span>
            </button>
          </div>

          {motHistoryError && <div className="message error-message" role="alert">{motHistoryError}</div>}
          {!motHistory && !motHistoryLoading && (
            <div className="mot-empty">
              <span className="empty-line-icon">▤</span>
              <div><strong>MOT records not loaded</strong><p>Look up a vehicle, then retrieve its MOT history to see the test timeline here.</p></div>
            </div>
          )}
          {motHistoryLoading && <p className="loading-note">Retrieving MOT records…</p>}
          {motHistory && motCount === 0 && <p className="mot-empty-text">No historical MOT test records were returned for this vehicle.</p>}
          {motCount > 0 && (
            <div className="mot-timeline">
              {motTests.map((test, index) => (
                <article className="mot-entry" key={test.motTestNumber || `${test.completedDate}-${index}`}>
                  <div className="timeline-marker"><span /></div>
                  <div className="mot-entry-content">
                    <div className="mot-entry-header">
                      <div><strong>{formatDate(test.completedDate)}</strong><span className="mot-mileage">{test.odometerValue ? `${Number(test.odometerValue).toLocaleString('en-GB')} ${test.odometerUnit || ''}` : 'Mileage not recorded'}</span></div>
                      <span className={`mot-result ${test.testResult?.toLowerCase() === 'passed' ? 'passed' : 'failed'}`}>{test.testResult || 'Unknown'}</span>
                    </div>
                    {test.expiryDate && <p className="expiry-line">Expiry date: {formatDate(test.expiryDate)}</p>}
                    {test.defects?.length > 0 ? (
                      <div className="mot-defects">
                        <strong>Recorded defects and advisories</strong>
                        {test.defects.map((defect, defectIndex) => (
                          <div className="mot-defect" key={`${defect.text}-${defectIndex}`}>
                            <div><span className="defect-type">{defect.type || 'UNCLASSIFIED'}</span>{defect.dangerous && <span className="dangerous-tag">DANGEROUS</span>}</div>
                            <p>{defect.text}</p>
                          </div>
                        ))}
                      </div>
                    ) : <p className="no-defects">No defects were recorded for this test.</p>}
                  </div>
                </article>
              ))}
            </div>
          )}
          {motHistory && <p className="mot-disclaimer">Historical MOT records show inspection findings at the time of testing. They do not confirm whether defects were subsequently repaired or whether they remain present.</p>}
        </section>

        <footer className="page-footer">
          <span>© 2026 Motorwise</span>
          <span>Vehicle information and historical inspection data · For guidance only</span>
        </footer>
      </main>
    </div>
  )
}

export default App
