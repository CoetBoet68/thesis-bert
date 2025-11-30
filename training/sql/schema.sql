CREATE TABLE IF NOT EXISTS bert_training (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    label TEXT NOT NULL,
    source TEXT NOT NULL,
    date_added TIMESTAMP NOT NULL DEFAULT NOW()
);
