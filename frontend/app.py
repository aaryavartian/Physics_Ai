import os
import streamlit as st
from api_client import api_client

# 1. Page Configuration
st.set_page_config(
    page_title="EngineeringPhysicsGPT",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Load CSS Custom Stylesheet
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("Custom CSS file not found.")

load_css()

# 3. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_subject" not in st.session_state:
    st.session_state.active_subject = "All Subjects"

# Fetch backend online status & metrics
backend_online, status_data = api_client.get_status()
is_configured = status_data.get("is_configured", False) if backend_online else False
doc_count = status_data.get("document_count", 0) if backend_online else 0
docs_list = status_data.get("documents", []) if backend_online else []

# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("### ⚛️ EngineeringPhysicsGPT")
    st.markdown("Version 1.1.0 (Production)")
    st.markdown("---")

    # Connection Status
    if backend_online:
        st.markdown('<div class="status-pill online">● Server Online</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill offline">● Server Offline</div>', unsafe_allow_html=True)
        st.error("Connection failed. Please run backend services.")

    st.markdown("### 📚 Subject Channels")
    # Subject selector mapping to folders
    subjects_options = [
        "All Subjects",
        "Quantum Mechanics",
        "Statistical Mechanics",
        "Solid State Physics",
        "Electromagnetism",
        "Nuclear Physics",
        "Electronics",
        "Mathematical Physics",
        "PYQs"
    ]
    
    # Store selected subject in session state
    st.session_state.active_subject = st.radio(
        "Select Active Subject",
        options=subjects_options,
        index=subjects_options.index(st.session_state.active_subject),
        help="Restricts RAG retrieval and equations solver selection to this subject."
    )

    st.markdown("### ⚙️ Workspace Configuration")
    show_solver = st.checkbox("📐 Open Solver Workspace", value=False, help="Toggles the side-by-side SymPy solver and NumPy plotter.")

    model_option = st.selectbox(
        "Generative LLM Model",
        options=["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
        index=0
    )

    st.markdown("### 📂 Upload Materials")
    st.write(f"Upload PDFs directly to **{st.session_state.active_subject}** channel:")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key="uploader"
    )
    
    if uploaded_files and st.button("Ingest to Channel", use_container_width=True):
        if not backend_online:
            st.error("Cannot upload: Server is offline.")
        else:
            files_to_send = []
            for uploaded_file in uploaded_files:
                file_bytes = uploaded_file.read()
                files_to_send.append((uploaded_file.name, file_bytes))
                
            with st.spinner("Processing files into subject database..."):
                # Send subject channel to save files in the correct folder
                success, response = api_client.upload_documents(
                    files=files_to_send, 
                    subject=st.session_state.active_subject
                )
                if success:
                    st.success(response.get("message", "Ingestion completed!"))
                    st.rerun()
                else:
                    st.error(f"Ingestion failed: {response.get('detail', 'Unknown error')}")

    # Database Statistics
    st.markdown("### 📊 Database Inventory")
    if backend_online:
        st.metric("Total Indexed Chunks", doc_count)
        with st.expander("Show Ingested Source Files"):
            if docs_list:
                for doc in docs_list:
                    st.markdown(f"- 📄 `{doc}`")
            else:
                st.info("No documents uploaded yet.")

# ================= MAIN SCREEN LAYOUT =================
st.markdown('<div class="main-title">Engineering Physics GPT</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">Active Channel: <b>{st.session_state.active_subject}</b></div>', unsafe_allow_html=True)

# Warning if Groq API Key is missing
if backend_online and not is_configured:
    st.warning("⚠️ GROQ_API_KEY is not configured in settings. RAG queries will return errors.")

# Set columns depending on solver visibility
if show_solver:
    col_chat, col_solver = st.columns([5, 4])
else:
    col_chat = st.container()
    col_solver = None

# --- COLUMN 1: CHAT PANEL ---
with col_chat:
    st.markdown("#### 💬 Physics Chat Assistant")
    chat_container = st.container()
    
    # Display Chat History inside container
    with chat_container:
        for message in st.session_state.messages:
            role = message["role"]
            content = message["content"]
            sources = message.get("sources", [])
            
            with st.chat_message(role):
                st.markdown(content)
                
                # Display citations
                if role == "assistant" and sources:
                    st.markdown("---")
                    st.markdown("##### 📄 References:")
                    grouped_sources = {}
                    for src in sources:
                        doc_name = src.get("source", "Unknown Source")
                        page = src.get("page", 1)
                        snippet = src.get("content", "")
                        
                        if doc_name not in grouped_sources:
                            grouped_sources[doc_name] = []
                        grouped_sources[doc_name].append((page, snippet))
                        
                    for doc_name, page_snippets in grouped_sources.items():
                        with st.expander(f"Source: {doc_name}"):
                            for page, snippet in page_snippets:
                                st.markdown(f"**Page {page}:**")
                                st.markdown(f"*{snippet}*")
                                st.markdown("---")

    # Chat Input Box
    user_query = st.chat_input("Ask a physics question...")

    if user_query:
        # Append User Message and refresh
        st.session_state.messages.append({"role": "user", "content": user_query})
        st.rerun()

# Process query outside message loops to avoid nesting warning
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    last_msg = st.session_state.messages[-1]["content"]
    with col_chat:
        with st.chat_message("assistant"):
            with st.spinner("Analyzing papers and generating response..."):
                # Pass active subject filter to restrict searches
                success, response = api_client.chat_query(
                    query=last_msg, 
                    model_name=model_option,
                    subject=st.session_state.active_subject
                )
                
                if success:
                    answer = response.get("answer", "")
                    sources = response.get("sources", [])
                    
                    st.markdown(answer)
                    
                    if sources:
                        st.markdown("---")
                        st.markdown("##### 📄 References:")
                        grouped_sources = {}
                        for src in sources:
                            doc_name = src.get("source", "Unknown Source")
                            page = src.get("page", 1)
                            snippet = src.get("content", "")
                            
                            if doc_name not in grouped_sources:
                                grouped_sources[doc_name] = []
                            grouped_sources[doc_name].append((page, snippet))
                            
                        for doc_name, page_snippets in grouped_sources.items():
                            with st.expander(f"Source: {doc_name}"):
                                for page, snippet in page_snippets:
                                    st.markdown(f"**Page {page}:**")
                                    st.markdown(f"*{snippet}*")
                                    st.markdown("---")
                                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                else:
                    error_msg = f"❌ Request Failed: {response.get('detail', 'An unknown error occurred.')}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": []
                    })
                st.rerun()

# --- COLUMN 2: SOLVER & REFERENCE WORKSPACE ---
if show_solver and col_solver is not None:
    with col_solver:
        st.markdown("#### 📐 Physics Solvers & Visualizers")
        
        tab_sympy, tab_numpy, tab_convert = st.tabs([
            "SymPy Equation Solver",
            "NumPy Distributions Plotter",
            "Units Converter"
        ])
        
        # 1. SymPy Solver Tab
        with tab_sympy:
            st.write("Solve formulas symbolically. Select an equation and enter all known variables.")
            if not backend_online:
                st.warning("SymPy solver unavailable (Server Offline).")
            else:
                # Retrieve formulas list from DB matching active subject channel
                active_subj_filter = None if st.session_state.active_subject == "All Subjects" else st.session_state.active_subject
                success, formulas = api_client.list_formulas(subject=active_subj_filter)
                
                if success and formulas:
                    formula_options = {f["name"]: f for f in formulas}
                    selected_name = st.selectbox("Select Formula", options=list(formula_options.keys()))
                    selected_formula = formula_options[selected_name]
                    
                    st.info(f"**Formula**: ${selected_formula['latex']}$")
                    st.markdown(f"*{selected_formula['meaning']}*")
                    
                    st.write("---")
                    st.markdown("##### Solve for Unknown Variable")
                    
                    unknown_var = st.selectbox(
                        "Target Variable (Solve For)",
                        options=list(selected_formula["variables"].keys())
                    )
                    
                    known_inputs = {}
                    for var_name, var_desc in selected_formula["variables"].items():
                        unit = selected_formula["units"].get(var_name, "")
                        if var_name == unknown_var:
                            st.text_input(f"{var_name} ({var_desc}) [{unit}]", value="SOLVED BY SYSTEM", disabled=True)
                        else:
                            known_inputs[var_name] = st.number_input(
                                f"{var_name} ({var_desc}) [{unit}]", 
                                value=0.0, 
                                format="%.5e",
                                key=f"sympy_{selected_formula['id']}_{var_name}"
                            )
                            
                    if st.button("Solve Symbolically", use_container_width=True):
                        with st.spinner("SymPy is solving the equations..."):
                            ok, res = api_client.solve_formula(selected_formula["id"], known_inputs)
                            if ok and res.get("success"):
                                st.success("Equations Solved!")
                                st.markdown(f"**Solved Variable**: `{res['target_variable']}`")
                                for idx, val in enumerate(res["solutions"]):
                                    st.markdown(f"**Solution {idx+1}:** `${res['target_variable']} = {val:g}$` (or `{val:.6e}`)")
                            else:
                                st.error(f"Solver Error: {res.get('error', 'Failed to resolve.')}")
                else:
                    st.info(f"No formulas found registered under the subject: {st.session_state.active_subject}")

        # 2. NumPy Distributions Plotter Tab
        with tab_numpy:
            st.write("Graph physics wavefunctions, probabilities, or decay equations computed over coordinate grids using NumPy.")
            
            if not backend_online:
                st.warning("NumPy visualizer unavailable (Server Offline).")
            else:
                dist_options = {
                    "1D Particle-in-a-Box Wavefunction": "wavefunction_1d",
                    "1D Particle-in-a-Box Probability Density": "probability_density_1d",
                    "Fermi-Dirac Distribution Curve": "fermi_dirac",
                    "EM Wave Field Attenuation": "em_attenuation"
                }
                
                selected_dist_label = st.selectbox("Select Distribution", options=list(dist_options.keys()))
                selected_dist_type = dist_options[selected_dist_label]
                
                params = {}
                # Render inputs dynamically based on selected distribution
                if selected_dist_type in ["wavefunction_1d", "probability_density_1d"]:
                    params["L"] = st.number_input("Box Width L (meters)", value=1e-9, format="%.5e", key="numpy_box_L")
                    params["n"] = st.number_input("Quantum Number n (integer)", value=1, min_value=1, step=1, key="numpy_box_n")
                elif selected_dist_type == "fermi_dirac":
                    params["E_f"] = st.number_input("Fermi Energy E_f (eV)", value=5.0, format="%.2f", key="numpy_fermi_ef")
                    params["T"] = st.number_input("Temperature T (Kelvin)", value=300.0, format="%.1f", key="numpy_fermi_T")
                elif selected_dist_type == "em_attenuation":
                    params["delta"] = st.number_input("Skin Depth \u03b4 (meters)", value=1e-3, format="%.5e", key="numpy_em_delta")
                    params["E_0"] = st.number_input("Initial Electric Field E_0 (V/m)", value=1.0, format="%.2f", key="numpy_em_e0")
                
                num_pts = st.slider("Grid Resolution (points)", min_value=50, max_value=500, value=200, step=50)
                
                if st.button("Generate & Plot", use_container_width=True):
                    with st.spinner("NumPy is evaluating distribution..."):
                        ok, res = api_client.evaluate_distribution(
                            distribution_type=selected_dist_type,
                            params=params,
                            num_points=num_pts
                        )
                        if ok and res.get("success"):
                            st.success("Plot Generated!")
                            
                            # Render line chart using streamlit native chart
                            import pandas as pd
                            chart_data = pd.DataFrame({
                                res.get("x_label", "X"): res["x"],
                                res.get("y_label", "Y"): res["y"]
                            })
                            chart_data = chart_data.set_index(res.get("x_label", "X"))
                            
                            st.subheader(res.get("title", "Physics Plot"))
                            st.line_chart(chart_data)
                        else:
                            st.error(f"Plotting Error: {res.get('error', 'Failed to generate coordinate grid.')}")

        # 3. Units Converter Tab
        with tab_convert:
            st.write("Convert physical constants and measurements between common units.")
            
            categories = ["Energy", "Length", "Mass", "Angle"]
            selected_category = st.selectbox("Dimension Category", options=categories, key="conv_category")
            
            conversion_types = {
                "Energy": ["ev_to_joules", "joules_to_ev"],
                "Length": ["angstrom_to_m", "m_to_angstrom", "nm_to_m", "m_to_nm", "micron_to_m", "m_to_micron"],
                "Mass": ["amu_to_kg", "kg_to_amu"],
                "Angle": ["deg_to_rad", "rad_to_deg"]
            }
            
            selected_conv = st.selectbox(
                "Conversion Type", 
                options=conversion_types[selected_category],
                key="conv_type"
            )
            
            input_value = st.number_input("Value to Convert", value=1.0, format="%.5e", key="conv_input")
            
            if st.button("Convert Unit", use_container_width=True, key="conv_btn"):
                ok, res = api_client.convert_unit(input_value, selected_category, selected_conv)
                if ok:
                    st.success("Conversion Complete!")
                    st.markdown(f"#### `{res['original_value']:g}` converts to: `{res['converted_value']:.8e}`")
