# Platform Architecture

## Product View

The platform is designed as an operational layer inside a pharmaceutical company's logistics system.
Only active deliveries should appear in the live dashboard. Idle trucks stay out of the main monitoring view.

The dashboard entity is not only a truck. It is the combination of:

- `truck_id`
- `shipment_id`
- `route_id`
- `trip_status`

This is important because a truck can carry more than one shipment, and each shipment can have different thermal constraints and risk profiles.

## Unified Data Pipeline

```text
IoT Sensors + Temperature Logs
Transport / Route Feeds
Refrigeration / Asset Monitoring
Shipment Master Data
  ->
Cross-Domain Feature Mapping
  ->
Probabilistic Sampling + Data Augmentation
  ->
Synthetic Unified Shipment Profiles
  ->
Feature Views Per Module
  ->
Model Predictions
  ->
Decision Fusion Layer
  ->
Live Dashboard + Alerts + Strategic Analytics
```

## Source Domains

### IoT Sensors and Temperature Logs

- cargo temperature
- humidity
- vibration
- door openings
- battery level
- timestamped sensor events

### Transport and Route Data

- origin / destination
- route identifier
- ETA and elapsed duration
- remaining distance
- weather and traffic exposure
- customs and checkpoint risk

### Refrigeration and Asset Monitoring

- truck refrigeration health
- cooling performance
- stability indicators
- equipment condition

### Shipment Master Data

- shipment identifier
- sample type
- packaging type
- allowed temperature range
- priority / handling requirements

## Unified Dataset Contract

The unified operational dataset should contain the minimum fields below:

- identifiers: `shipment_id`, `truck_id`, `route_id`, `sensor_serial`
- live state: `timestamp`, `trip_status`, `checkpoint`
- location: `origin`, `destination`
- sensor state: `cargo_temperature_c`, `ambient_temperature_c`, `humidity_pct`, `vibration_index`, `door_open_count`, `battery_level_pct`
- refrigeration state: `cooling_health_score`
- trip context: `distance_km`, `remaining_distance_km`, `planned_duration_h`, `elapsed_duration_h`, `eta_delay_h`
- risk context: `weather_risk`, `traffic_risk`, `customs_risk`, `carrier_reliability`
- shipment context: `package_type`, `sample_type`, `min_allowed_temp_c`, `max_allowed_temp_c`
- decision outputs: `anomaly_score`, `risk_score`, `delay_probability`, `recommended_route_id`, `alert_level`

## Module Feature Views

The unified dataset is the source of truth. The modules do not read unrelated raw files directly.
Instead, each module receives a focused feature view:

- anomaly detector -> sensor behavior view
- risk predictor -> shipment + environment + refrigeration context
- delay estimator -> route progress + network conditions
- routing optimizer -> route candidates + upstream risk and delay signals

## Advanced Data Engineering Techniques

The current pipeline applies three explicit data-engineering techniques before dashboard generation:

### Data Augmentation

Operational variability is enriched by controlled perturbations on:

- weather stress
- congestion delay
- refrigeration degradation
- sensor drift

These scenario shocks create broader but still plausible shipment conditions.

### Cross-Domain Feature Mapping

Feature records are linked across datasets using shared operational descriptors:

- route key
- weather band
- route complexity band
- thermal sensitivity band

This allows sensor behavior, transport context, and route context to be fused into one shipment profile.

### Probabilistic Sampling

Synthetic shipment seeds are sampled from empirical route distributions and conditionally matched feature pools.
This preserves the statistical character of the original datasets instead of creating arbitrary combinations.

## Synthetic Shipment Reconstruction

Each synthetic shipment profile combines:

- environmental conditions
- transport characteristics
- sensor behavior
- route context

This reconstruction logic lives in:

- `src/cold_chain_ai/data/synthetic_shipments.py`

## Decision Fusion Layer

Each active shipment should produce a live decision record such as:

```text
shipment_id: SHP-00124
truck_id: TRUCK-0007
trip_status: in_transit
anomaly_detected: true
risk_score: 0.74
delay_probability: 0.42
recommended_route_id: PAR-NYC-ALT-2
alert_level: critical
recommended_action: reroute and dispatch cold-chain response
```

## Live Dashboard Rules

### Display Logic

Show only trucks / shipments with one of these statuses:

- `in_transit`
- `at_checkpoint`
- `delayed`
- `risk_alert`

Hide:

- `idle`
- `assigned`
- `completed`

### Live Dashboard Fields

- truck ID
- shipment ID
- route ID
- current location / checkpoint
- current temperature and allowed range
- anomaly status
- risk score
- delay probability
- ETA delay
- recommended route
- alert level
- recommended action
- last sensor update

## Risk Thresholding

Use four operational levels instead of a binary green/red split:

- `0.00 - 0.30` -> safe
- `0.30 - 0.50` -> watch
- `0.50 - 0.70` -> high
- `0.70 - 1.00` -> critical

This gives operations teams early warning before a shipment becomes critical.

## Strategic Decision Support

The planning interface should support:

- historical shipment performance
- carrier comparison
- route comparison
- scenario simulation under weather / delay / sensor stress
- trend analysis for recurring risk patterns

## Current Code Mapping

- unified schema: `src/cold_chain_ai/data/schemas/unified.py`
- unified dataset builder: `src/cold_chain_ai/data/unified_pipeline.py`
- module feature views: `src/cold_chain_ai/features/feature_views.py`
- live operations service: `src/cold_chain_ai/services/live_operations_service.py`
- dashboard intelligence layer: `src/cold_chain_ai/services/intelligence_service.py`
