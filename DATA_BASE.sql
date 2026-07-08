-- USERS TABLE (for login + identity)
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    name TEXT NOT NULL,
    dob DATE NOT NULL,
    gender TEXT CHECK (gender IN ('male','female','other')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- USER PROFILE TABLE 
-- (for lifestyle, health condition, and data from your CSV)
CREATE TABLE user_profile (
    profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    smoking TEXT CHECK (smoking IN ('yes','no')),
    physical_activity TEXT CHECK (physical_activity IN ('low','medium','high')),
    exercise TEXT CHECK (exercise IN ('low','medium','high')),
    existing_conditions INTEGER DEFAULT 0,
    current_health_condition TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    FOREIGN KEY (user_id) REFERENCES users(user_id)
        ON DELETE CASCADE
);

-- PREDICTION HISTORY TABLE
-- (stores ONLY the predicted health risk)
CREATE TABLE predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,

    prediction TEXT CHECK (
        prediction IN (
            'Asthma Attack',
            'Fatigue / Mild Discomfort',
            'No Significant Risk',
            'Respiratory Distress'
        )
    ),

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (user_id) REFERENCES users(user_id)
        ON DELETE CASCADE
);
