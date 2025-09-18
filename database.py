import sqlite3

def create_db():
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    
    # Create the feedback table if it doesn't already exist
    c.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            medicine TEXT NOT NULL,
            feedback TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def insert_feedback(medicine, feedback):
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    c.execute('INSERT INTO feedback (medicine, feedback) VALUES (?, ?)', (medicine, feedback))
    conn.commit()
    conn.close()

def get_all_feedback():
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    c.execute('SELECT * FROM feedback')
    rows = c.fetchall()
    conn.close()
    return rows

def save_feedback(medicine, feedback):
    connection = sqlite3.connect('feedback.db')
    cursor = connection.cursor()

    # Insert feedback into the table
    cursor.execute('''INSERT INTO feedback (medicine, feedback) VALUES (?, ?)''', (medicine, feedback))

    # Commit the changes and close the connection
    connection.commit()
    connection.close()