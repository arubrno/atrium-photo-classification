## ADDED Requirements

### Requirement: Service start command
The command line SHALL provide a `serve` subcommand that starts the HTTP
service in the foreground. `serve` SHALL take its configuration from the
same environment variables as the service (such as `MODEL_DIR`,
`MODEL_REPO`, `DEVICE`, `PORT` and the request limits) and SHALL exit
with a non-zero status and the service's error message when that
configuration is invalid. When the service dependencies are not
installed, `serve` SHALL exit with a non-zero status and an error naming
the `service` extra to install.

#### Scenario: Service started from the command line
- **WHEN** `atrium-photo-classification serve` runs with `MODEL_REPO`
  set
- **THEN** the HTTP service listens on `PORT` and answers `GET /health`

#### Scenario: Missing model configuration
- **WHEN** `atrium-photo-classification serve` runs with neither
  `MODEL_DIR` nor `MODEL_REPO` set
- **THEN** it exits with a non-zero status and an error stating that
  `MODEL_DIR` or `MODEL_REPO` is required

#### Scenario: Service extra not installed
- **WHEN** `atrium-photo-classification serve` runs in an installation
  without the `service` extra
- **THEN** it exits with a non-zero status and an error telling the user
  to install the `service` extra
