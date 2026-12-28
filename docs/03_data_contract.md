# CreditGuard – Data Contract

## A. ULB benchmark dataset

Expected columns: `Time`, `V1` ... `V28`, `Amount`, `Class`.

- `Class=0`: legitimate in the benchmark.
- `Class=1`: fraud in the benchmark.
- `V1`–`V28`: anonymized PCA components; semantic interpretation is unavailable.
- `Time`: elapsed seconds relative to the dataset's first transaction, not a calendar timestamp.
- `Amount`: benchmark transaction amount; do not assume INR or USD without source documentation.

Validation rules: required columns present; numeric feature values; `Class` in {0,1}; non-negative amount; inspect nulls and duplicates; report class prevalence. Preserve source file unchanged.

## B. Synthetic payment event schema

| Field | Type | Required | Meaning |
|---|---|---:|---|
| event_id | string | yes | Unique event identifier |
| transaction_id | string | yes | Synthetic transaction identifier |
| event_timestamp | ISO-8601 UTC | yes | Event time |
| amount | decimal | yes | Non-negative transaction amount |
| currency | ISO 4217 string | yes | Currency code |
| merchant_token | string | yes | Synthetic/tokenized merchant key |
| payment_status | enum | yes | approved, declined, pending, reversed |
| customer_token | string | no | Synthetic/tokenized customer key |
| device_token | string | no | Synthetic/tokenized device key |
| processor_token | string | no | Synthetic/tokenized processor key |
| channel | enum | no | web, app, recurring, other |
| attempt_number | integer | no | Payment attempt sequence |
| fraud_label | integer/null | no | Ground-truth label only in controlled experiments |
| chargeback_label | integer/null | no | Delayed outcome label; not equivalent to fraud |

## C. Prohibited fields

PAN, CVV, PIN, magnetic-stripe/track data, authentication secrets, raw bank credentials, and unnecessary direct identifiers.

## D. Label discipline

A decline is not proof of fraud. A chargeback is not always fraud. An anomaly is not a fraud label. Labels must include source, definition, observation window and timestamp. Avoid using outcomes that occur after the prediction timestamp as model input.
