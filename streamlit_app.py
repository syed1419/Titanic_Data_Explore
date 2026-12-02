import streamlit as st

st.title("Simple Query App")

# Textbox for user input
user_query = st.text_input("Enter your query:")

# Button to send
if st.button("Submit"):
    if user_query.strip():

        print(type(user_query))
        # Backend ko yaha query milti hai (abhi text form me show kar rahe hain)
        st.write("You entered:")
        st.code(user_query, language="text")

        # Yaha baad me aap apna backend processing code likh sakte ho
        # Example:
        # result = my_backend_function(user_query)
        # st.write(result)
    else:
        st.warning("Please type something before submitting.")
