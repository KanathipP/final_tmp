CREATE TABLE IF NOT EXISTS fl_trainings (
    id             SERIAL PRIMARY KEY,
    fl_training_id TEXT NOT NULL UNIQUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS training_clients (
    id             SERIAL PRIMARY KEY,
    fl_training_id TEXT NOT NULL REFERENCES fl_trainings(fl_training_id) ON DELETE CASCADE,
    partition_id   INT NOT NULL,
    role           TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (fl_training_id, partition_id)
);

CREATE TABLE IF NOT EXISTS client_states (
    id         SERIAL PRIMARY KEY,
    client_id  INT NOT NULL REFERENCES training_clients(id) ON DELETE CASCADE,
    state      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS training_graphs (
    id            SERIAL PRIMARY KEY,
    client_id     INT NOT NULL REFERENCES training_clients(id) ON DELETE CASCADE,
    server_round  INT NOT NULL,
    optimizer     TEXT,
    learning_rate DOUBLE PRECISION,
    num_epochs    INT,
    batch_size    INT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (client_id, server_round)
);

CREATE TABLE IF NOT EXISTS training_graph_points (
    id                   SERIAL PRIMARY KEY,
    graph_id             INT NOT NULL REFERENCES training_graphs(id) ON DELETE CASCADE,
    epoch                INT NOT NULL,
    trained_batch        INT,
    train_loss           DOUBLE PRECISION,
    val_loss             DOUBLE PRECISION,
    accuracy             DOUBLE PRECISION,
    epoch_elapsed_time   DOUBLE PRECISION,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (graph_id, epoch)
);

CREATE TABLE IF NOT EXISTS testing_graphs (
    id         SERIAL PRIMARY KEY,
    client_id  INT NOT NULL REFERENCES training_clients(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (client_id)
);

CREATE TABLE IF NOT EXISTS testing_graph_points (
    id           SERIAL PRIMARY KEY,
    graph_id     INT NOT NULL REFERENCES testing_graphs(id) ON DELETE CASCADE,
    server_round INT NOT NULL,
    criterion    TEXT,
    batch_size   INT,
    test_loss    DOUBLE PRECISION,
    accuracy     DOUBLE PRECISION,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (graph_id, server_round)
);
