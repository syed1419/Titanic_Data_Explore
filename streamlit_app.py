
import streamlit as st
import pandas as pd
import duckdb
import sqlglot
from sqlglot import exp
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

# =========================================
# LOAD ENVIRONMENT VARIABLES
# =========================================

load_dotenv()

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Titanic AI Data Analyst",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Dataset AI Analyst")

st.markdown(
    "Ask questions about the Titanic dataset "
    "in natural language using OpenRouter AI."
)

st.caption(
    "Powered by OpenRouter | Free Models | DuckDB | Streamlit"
)

# =========================================
# OPENROUTER API CONFIGURATION
# =========================================

api_key = os.getenv("OPENROUTER_API_KEY", "")

# Streamlit Cloud Secrets support
try:
    api_key = st.secrets.get(
        "OPENROUTER_API_KEY",
        api_key
    )
except Exception:
    pass

MODEL = "openrouter/free"

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Titanic AI Data Analyst"
    },
    timeout=60.0,
    max_retries=2
)

# =========================================
# LOAD DATASET
# =========================================

@st.cache_data
def load_dataset():

    file_path = "Titanic-Dataset.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "Titanic-Dataset.csv not found in project folder."
        )

    try:
        df = pd.read_csv(file_path)

    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            encoding="latin1"
        )

    # Clean column names
    df.columns = [
        str(col).strip().replace(" ", "_")
        for col in df.columns
    ]

    return df


try:
    df = load_dataset()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# =========================================
# DATASET INFORMATION
# =========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Passengers",
    f"{len(df):,}"
)

col2.metric(
    "Total Columns",
    len(df.columns)
)

col3.metric(
    "Missing Values",
    f"{df.isnull().sum().sum():,}"
)

with st.expander("📊 View Dataset Preview"):

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

with st.expander("📋 Dataset Information"):

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        info,
        use_container_width=True
    )

# =========================================
# DATABASE SETUP
# =========================================

@st.cache_resource
def create_database():

    con = duckdb.connect(database=":memory:")

    # Restrict external file access
    con.execute(
        "SET enable_external_access = false"
    )

    con.execute(
        "SET autoload_known_extensions = false"
    )

    con.execute(
        "SET autoinstall_known_extensions = false"
    )

    con.register("titanic_df", df)

    con.execute("""
        CREATE TABLE titanic AS
        SELECT * FROM titanic_df
    """)

    return con


con = create_database()

# =========================================
# OPENROUTER CLIENT
# =========================================

def get_openrouter_client():

    if not api_key:
        raise ValueError(
            "OpenRouter API key not found. "
            "Please add OPENROUTER_API_KEY "
            "to your .env file."
        )

    return client


# =========================================
# GENERATE SQL USING OPENROUTER
# =========================================

def generate_sql(question):

    client = get_openrouter_client()

    schema = []

    for col in df.columns:

        schema.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "sample_values": [
                str(x)
                for x in df[col].dropna().head(3).tolist()
            ]
        })

    system_prompt = f"""
You are an expert data analyst.

You are analyzing the Titanic passenger dataset.

DATABASE TABLE:
titanic

DATABASE SCHEMA:
{json.dumps(schema, indent=2)}

YOUR TASK:
Convert the user's natural language question into
one valid DuckDB SQL SELECT query.

STRICT RULES:

1. Only generate SELECT queries.
2. Use only the table named titanic.
3. Use only columns present in the schema.
4. Never generate INSERT, UPDATE, DELETE, DROP,
   CREATE, ALTER, COPY or other modification commands.
5. Do not invent column names.
6. Handle NULL values correctly.
7. Use SQL aggregations for numerical calculations.
8. For survival analysis:
   Survived = 1 means survived.
   Survived = 0 means did not survive.
9. Return only SQL, without Markdown or explanation.
10. Never assume a value that is not present in the data.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    sql = response.choices[0].message.content

    if not sql:
        raise ValueError(
            "The AI returned an empty SQL response."
        )

    return sql.strip()


# =========================================
# VALIDATE SQL
# =========================================

def validate_sql(sql):

    sql = sql.strip()

    # Remove Markdown code fences if returned
    if sql.startswith("```"):
        sql = sql.replace("```sql", "")
        sql = sql.replace("```", "").strip()

    # Remove one optional trailing semicolon
    if sql.endswith(";"):
        sql = sql[:-1].strip()

    # Reject multiple SQL statements
    if ";" in sql:
        raise ValueError(
            "Multiple SQL statements are not allowed."
        )

    parsed = sqlglot.parse_one(
        sql,
        read="duckdb"
    )

    # Only SELECT queries allowed
    if not isinstance(parsed, (exp.Select, exp.Union)):
        raise ValueError(
            "Only SELECT queries are permitted."
        )

    # Only Titanic table can be accessed
    tables = parsed.find_all(exp.Table)

    if not tables:
        raise ValueError(
            "Query must access the Titanic table."
        )

    for table in tables:

        if table.name.lower() != "titanic":
            raise ValueError(
                "Only the titanic table is allowed."
            )

    return sql


# =========================================
# EXECUTE SQL
# =========================================

def execute_sql(sql):

    safe_sql = validate_sql(sql)

    result = con.execute(
        safe_sql
    ).fetchdf()

    return result


# =========================================
# GENERATE NATURAL LANGUAGE ANSWER
# =========================================

def explain_result(question, sql, result):

    client = get_openrouter_client()

    result_text = result.head(100).to_string(
        index=False
    )

    prompt = f"""
You are a professional data analyst.

The user asked:
{question}

SQL query executed:
{sql}

Actual result from Titanic dataset:
{result_text}

Your task:

1. Answer the user's question clearly.
2. Explain the result in simple English.
3. Use actual numbers from the SQL result.
4. Do not invent statistics or facts.
5. If the result is empty, explain that no matching
   records were found.
6. Mention any relevant limitations.
7. Keep the answer concise and understandable.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError(
            "The AI returned an empty explanation."
        )

    return answer.strip()


# =========================================
# CHAT INTERFACE
# =========================================

st.divider()

st.subheader("💬 Ask Your Question")

st.markdown(
    "Ask anything about passengers, survival, "
    "age, gender, fares, and passenger classes."
)

suggestions = [
    "How many passengers were on the Titanic?",
    "What was the survival rate?",
    "How many male and female passengers survived?",
    "What was the average age of passengers?",
    "Which passenger class had the highest survival rate?",
    "Show the top 10 passengers with the highest fare."
]

with st.expander("💡 Example Questions"):

    for q in suggestions:
        st.markdown(f"- {q}")

# =========================================
# CHAT HISTORY
# =========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("data") is not None:

            st.dataframe(
                message["data"],
                use_container_width=True
            )

# =========================================
# USER INPUT
# =========================================

question = st.chat_input(
    "Ask a question about the Titanic dataset..."
)

if question:

    if not api_key:

        st.error(
            "OpenRouter API key not found. "
            "Add OPENROUTER_API_KEY to your .env file."
        )

        st.stop()

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # =====================================
    # GENERATE AI ANSWER WITH ERROR DETAILS
    # =====================================

    with st.chat_message("assistant"):

        stage = "Starting request"

        try:

            with st.spinner(
                "OpenRouter AI is analyzing your question..."
            ):

                # Step 1: Generate SQL
                stage = "SQL generation (OpenRouter API request)"

                sql = generate_sql(question)

                # Step 2: Validate and execute SQL
                stage = "SQL validation / DuckDB execution"

                result = execute_sql(sql)

                # Step 3: Generate explanation
                stage = "Answer generation (OpenRouter API request)"

                answer = explain_result(
                    question,
                    sql,
                    result
                )

            st.markdown(answer)

            # Show generated SQL
            with st.expander("🔍 View Generated SQL"):

                st.code(
                    sql,
                    language="sql"
                )

            # Show actual query result
            if not result.empty:

                with st.expander("📊 View Actual Query Result"):

                    st.dataframe(
                        result,
                        use_container_width=True
                    )

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "data": result if not result.empty else None
            })

        except Exception as e:

            error_message = (
                f"Unable to process your question during: "
                f"{stage}. {type(e).__name__}: {str(e)}"
            )

            st.error(error_message)

            st.write("**Error stage:**", stage)

            st.write(
                "**Error type:**",
                type(e).__name__
            )

            st.write(
                "**Error details:**",
                str(e)
            )

            # HTTP status code
            status_code = getattr(e, "status_code", None)

            if status_code is not None:

                st.write(
                    "**HTTP status code:**",
                    status_code
                )

            # Request ID
            request_id = getattr(e, "request_id", None)

            if request_id:

                st.write(
                    "**Request ID:**",
                    request_id
                )

            # API response body
            error_body = getattr(e, "body", None)

            if error_body is not None:

                st.write("**API response body:**")

                if isinstance(error_body, (dict, list)):
                    st.json(error_body)

                else:
                    st.code(str(error_body))

            st.info(
                "Please share the error stage, error details, "
                "and API response body for troubleshooting. "
                "Do not share your API key."
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })


# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("🚢 Titanic AI Analyst")

st.sidebar.success(
    "Dataset loaded successfully!"
)

st.sidebar.write(
    "Dataset:",
    "Titanic-Dataset.csv"
)

st.sidebar.write(
    "Rows:",
    len(df)
)

st.sidebar.write(
    "Columns:",
    len(df.columns)
)

st.sidebar.write(
    "AI Model:",
    MODEL
)

if st.sidebar.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()

st.sidebar.markdown("---")

st.sidebar.caption(
    "Natural Language Data Analysis | OpenRouter"
)
