# Uncertainty Cat relocation notice

This branch serves https://uncertaintycat.streamlit.app/ through Streamlit Community Cloud.
Visitors can follow the link to https://uncertaintycat.com/.

Deploy the root streamlit_app.py from the codex/streamlit-uncertaintycat branch of
MLegkovskis/UncertaintyCat. Use Python 3.13 and the uncertaintycat subdomain.

Streamlit is the single direct dependency, pinned in requirements.txt.
Community Cloud builds the environment and manages hibernation. The app serves
static text and a link, with no external requests during startup.
