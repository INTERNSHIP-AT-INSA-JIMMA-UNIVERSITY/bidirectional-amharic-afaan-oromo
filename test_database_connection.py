from api.database import test_database_connection

if test_database_connection():
    print("SUCCESS: PostgreSQL connection established!")