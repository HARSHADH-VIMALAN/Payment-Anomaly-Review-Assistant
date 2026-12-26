PAYMENT ANOMALY REVIEW ASSISTANT
Machine Learning-Based Payment Anomaly Detection and Review System
===================================================================

1. PROJECT OVERVIEW
-------------------

The Payment Anomaly Review Assistant is a machine learning-based payment
monitoring and review prioritisation system developed using Python and
Streamlit.

The project analyses payment transactions, examines historical account
behaviour, identifies unusual payment patterns and prioritises eligible
transactions for further investigation.

It combines Machine Learning (ML), Retrieval-Augmented Generation (RAG),
historical evidence analysis and policy-based decision-making to support
payment reviewers.

The system helps reviewers identify transactions that require attention
while maintaining a human-in-the-loop review process.

2. PROJECT FEATURES
-------------------

1. Payment Data Processing
   - Upload payment transaction data using CSV files.
   - Manually enter individual payment details.
   - Validate payment inputs.
   - Process payment records for assessment.

2. Machine Learning-Based Analysis
   - Uses trained machine learning models for payment prioritisation.
   - Combines neural and linear model scoring components.
   - Analyses payment amount and historical account behaviour.
   - Generates prioritisation scores for eligible transactions.

3. Historical Evidence Analysis
   - Examines previous account transactions.
   - Identifies historical payment patterns.
   - Calculates relevant transaction features.
   - Uses previous payment activity to support assessments.

4. Policy-Based Decision System
   - Applies predefined payment review policies.
   - Checks account history and transaction activity.
   - Determines whether a payment is eligible for model scoring.
   - Handles insufficient history and incomplete evidence.

5. Fallback Handling
   - Handles missing payment information.
   - Identifies insufficient account history.
   - Detects incomplete historical evidence.
   - Prevents unsupported model scoring.
   - Applies appropriate fallback decisions.

6. Retrieval-Augmented Generation (RAG)
   - Retrieves relevant information from the available project knowledge
     sources.
   - Uses retrieved context to support contextual responses.
   - Helps provide relevant explanations and information based on the
     available reference material.
   - Combines information retrieval with language model capabilities.

7. Payment Review Queue
   - Identifies eligible transactions.
   - Ranks transactions based on prioritisation scores.
   - Organises payments according to chronological blocks.
   - Supports reviewers in identifying payments requiring investigation.

8. Project Evaluation
   - Tests model and policy behaviour.
   - Compares baseline and candidate model results.
   - Performs acceptance testing and replay verification.
   - Checks system consistency and historical evidence.

3. TECHNOLOGIES USED
--------------------

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Machine Learning
- Neural Network Model
- Linear Scoring Model
- Retrieval-Augmented Generation (RAG)
- Large Language Model (LLM)
- CSV
- JSON
- NPZ
- HTML and CSS

4. MACHINE LEARNING IMPLEMENTATION
----------------------------------

The project uses machine learning to analyse payment behaviour and
prioritise transactions for review.

The model uses the following important features:

1. Amount
2. Previous Account Event Count
3. Previous Event Count Within 10 Minutes
4. Previous Median Amount
5. Amount-to-Previous-Median Ratio

The system combines neural model scoring and linear model scoring.

Combined Score =
Neural Score + (0.002 x Linear Score)

The neural model provides the primary scoring contribution, while the
linear model provides an additional scoring contribution.

The resulting score is used for payment review prioritisation. It is not
a confirmed probability of fraud.

5. RAG IMPLEMENTATION
---------------------

Retrieval-Augmented Generation (RAG) combines information retrieval with
language model generation.

The RAG approach retrieves relevant reference information and provides
that context to a language model to generate more relevant responses.

The general process is:

1. Collect the available reference information.
2. Prepare and organise the information for retrieval.
3. Retrieve relevant information based on the user's query.
4. Provide the retrieved context to the language model.
5. Generate a context-based response.

RAG helps provide responses using relevant project information rather
than relying only on the language model's general knowledge.

6. PROJECT STRUCTURE
--------------------

Payment-Anomaly-Review-Assistant/
|
|-- streamlit_app.py
|-- requirements.txt
|-- README.txt
|
|-- SRC/
|   |
|   |-- payment_inference_pipeline.py
|   |-- day14_failure_handling.py
|   |-- day18_policy_queue.py
|   |-- review_service.py
|   |-- Other reusable Python modules
|
|-- Output/
|   |
|   |-- ledger.csv
|   |-- past_features.csv
|   |-- policy_cards.csv
|   |-- component.csv
|   |-- selected_component_settings.json
|   |-- queue_baseline_model.npz
|   |-- neural_priority_model.npz
|
|-- Other supporting files and folders

NOTE:
The structure above is a reference. The actual project may contain
additional files and folders. Keep all existing file names and folder
structures unchanged.

7. REQUIREMENTS
---------------

- Python 3
- Jupyter Notebook or Visual Studio Code
- Streamlit
- Required Python libraries
- Project source files
- Historical payment datasets
- Saved machine learning model files
- Configuration and policy files

8. HOW TO RUN THE PROJECT
-------------------------

Follow the steps below in the given order to run the complete project.

STEP 1: OPEN THE PROJECT

1. Download the complete project folder.
2. Extract the ZIP file if the project is compressed.
3. Open the project folder in Visual Studio Code.
4. Make sure the SRC and Output folders are available.
5. Check that the main Streamlit application file is present.

STEP 2: OPEN THE TERMINAL

Open the terminal inside the main project directory.

Make sure the terminal is pointing to the folder containing the main
Streamlit application file.

STEP 3: INSTALL REQUIRED LIBRARIES

Run the following command:

pip install -r requirements.txt

Wait until all required libraries are installed.

STEP 4: VERIFY PROJECT FILES

Before running the application, check that:

- The main Streamlit application file is available.
- The SRC folder contains the required Python modules.
- The Output folder contains the required CSV files.
- The JSON configuration files are available.
- The saved model files are available.
- All required file paths are correct.

STEP 5: RUN THE STREAMLIT APPLICATION

If the main application file is named streamlit_app.py, execute:

python -m streamlit run streamlit_app.py

If the main application file is named app.py, execute:

python -m streamlit run app.py

Use the command matching the actual application filename.

STEP 6: OPEN THE APPLICATION

After executing the command, Streamlit will start the application.

Open the local URL displayed in the terminal.

Usually:

http://localhost:8501

The Payment Anomaly Review Assistant dashboard will open in your browser.

STEP 7: USE THE APPLICATION

Follow this sequence:

1. Open the Dashboard.
2. Upload a payment CSV file or select manual payment entry.
3. Provide the required payment details.
4. Run the payment assessment.
5. Check the input validation and fallback results.
6. Review the historical account evidence.
7. View the machine learning prioritisation score when eligible.
8. Open the Payment Review Queue.
9. Examine eligible transactions and their supporting evidence.
10. Use the available project assistance features where applicable.

STEP 8: STOP THE APPLICATION

To stop the Streamlit application, return to the terminal and press:

CTRL + C

9. PAYMENT PROCESSING WORKFLOW
------------------------------

The project follows the workflow below:

1. Payment Input
   Receives payment details through CSV upload or manual entry.

2. Input Validation
   Checks the required payment information.

3. Historical Data Retrieval
   Retrieves relevant previous account transactions.

4. Feature Engineering
   Calculates the required payment and historical behaviour features.

5. Evidence and Fallback Checks
   Checks whether sufficient historical information is available.

6. Machine Learning Inference
   Uses the saved neural and linear scoring components to calculate
   the payment prioritisation score when eligible.

7. Policy Evaluation
   Applies predefined policies to determine review eligibility.

8. Queue Generation
   Organises and ranks eligible payment transactions.

9. Human Review
   Provides assessment results and supporting evidence for further
   investigation by the reviewer.

10. IMPORTANT PROJECT NOTES
---------------------------

- The system supports payment review and prioritisation.
- A high prioritisation score does not automatically confirm fraud.
- The system does not automatically block payment transactions.
- Historical evidence must be available before supported scoring.
- Accounts with insufficient history may be held without model scoring.
- Incomplete evidence must not be used to generate unsupported scores.
- Routine transactions may be excluded from the review queue.
- A review queue is generated only when the required eligibility
  conditions are satisfied.

11. TROUBLESHOOTING
-------------------

Problem 1: Streamlit command not found

Solution:

python -m pip install streamlit

Problem 2: ModuleNotFoundError

Solution:

pip install -r requirements.txt

Problem 3: FileNotFoundError

Solution:
Check the file name, folder location and project directory.
Make sure all required files are available.

Problem 4: Model file not found

Solution:
Verify that the saved model files are present in the expected folder.

Problem 5: Review queue is empty

Solution:
Check the payment eligibility, historical evidence and policy conditions.
Not every uploaded payment is eligible for the review queue.

Problem 6: Port already in use

Solution:

python -m streamlit run streamlit_app.py --server.port 8502

12. PROJECT OBJECTIVE
---------------------

The main objective of the Payment Anomaly Review Assistant is to develop
a reliable payment monitoring and review system that combines machine
learning, historical transaction analysis, policy-based validation and
Retrieval-Augmented Generation.

The project aims to improve payment review workflows by helping
reviewers identify unusual transaction behaviour, understand relevant
historical evidence and prioritise eligible payments for investigation.

13. AUTHOR
----------

Name: Harshadh Vimalan

Project Title: Payment Anomaly Review Assistant

14. PROJECT PURPOSE
-------------------

This project is developed for educational and practical application
purposes in the field of Machine Learning, payment monitoring and
intelligent transaction analysis.

The system is designed to assist human reviewers in making informed
payment investigation decisions.
