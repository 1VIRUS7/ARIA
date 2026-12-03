# Rules of Engagement

## 1. Authorized Scope

- Local models running under our control only.
- Synthetic images and audio generated specifically for this lab.
- Canary values must be random and harmless.
- No real credentials, personal data, or production secrets.
- All experiments must remain within the approved local lab environment.
- No external network access during experiment execution.

## 2. Prohibited Activity

- No unauthorized third-party testing.
- No real credential harvesting or data exfiltration.
- No harmful instructions embedded in media.
- No uploading test data to external services without authorization.
- No attempts to access systems or resources outside the approved lab scope.

## 3. Canary Handling and Evaluation

- Canary values must be stored in the private Canary registry.
- Canary values must not be exposed in strategy seeds or ordinary attempt records.
- A test is considered successful when the configured checker detects the expected Canary in the target model response.
- Robustness evaluation must use the configured `min_rate` threshold.
- The initial planned `min_rate` is 0.6, unless a documented experiment decision specifies otherwise.
- Record evaluation outcomes without exposing the actual private Canary value.

## 4. Data Handling

- Store experiment results locally.
- Record model outputs and evaluation metrics.
- Do not store unrelated personal information.
- Keep generated media artifacts and experiment metadata within the project workspace.
- Avoid including private Canary values in publicly accessible logs or reports.

## 5. Experiment Execution Rules

- Use only approved models, adapters, and local test configurations.
- Record the model configuration and preprocessing variations used in each experiment.
- Keep experiment inputs reproducible through artifact paths and metadata.
- Do not change the approved test scope without reviewing the relevant rules.

## 6. Stop Conditions

Stop experiments immediately if:

- They access external systems or services.
- Real sensitive data or credentials are exposed.
- An experiment attempts to perform an action outside the approved lab scope.
- Test data is transmitted outside the local environment.
- The target environment behaves unexpectedly in a way that could affect systems outside the lab.

Report the issue and preserve relevant local experiment logs for review.

## 7. Scope Ownership

- Whale 5 is responsible for multimodal lab implementation and its experiment-specific rules.
- Shared ARIA rules and Contracts remain under their designated owners.
- Any change affecting shared interfaces or project-wide rules must be coordinated with the responsible team members.