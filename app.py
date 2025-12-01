import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import interp1d
import io
from datetime import datetime

# -----------------------------------------------------------
# 0. 설정 (Configuration)
# -----------------------------------------------------------
# 노이즈 주파수 마커 표시 여부 (60Hz, 300Hz)
# True: 마커 표시, False: 마커 숨김
SHOW_NOISE_MARKERS = False

# VC-Curve 기준값
VC_CRITERIA = {
    "VC-A": {"val": 50, "desc": "Microscopes", "color": "gray"},
    "VC-B": {"val": 25, "desc": "Optical Balances", "color": "gray"},
    "VC-C": {"val": 12.5, "desc": "Lithography (1um)", "color": "gray"},
    "VC-D": {"val": 6.25, "desc": "SEM / TEM", "color": "#888"},
    "VC-E": {"val": 3.12, "desc": "AFM / Nanotech", "color": "red"}
}

# -----------------------------------------------------------
# 1. 설정 및 CSS
# -----------------------------------------------------------
st.set_page_config(layout="wide", page_title="Vibration Analyzer Pro", page_icon="📉")

st.markdown("""
<style>
    .block-container {padding-top: 1rem; padding-bottom: 3rem;}
    
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        padding: 15px !important;
        border-radius: 10px !important;
        border: 1px solid #e0e0e0 !important;
        color: #000000 !important;
    }
    
    div[data-testid="stMetricLabel"] {
        color: #444444 !important;
        font-weight: bold !important;
    }
    
    div[data-testid="stMetricValue"] {
        color: #000000 !important;
    }
    
    div[data-testid="stMetricLabel"] > div, 
    div[data-testid="stMetricLabel"] > label, 
    div[data-testid="stMetricLabel"] p {
        color: #444444 !important;
    }

    div.row-widget.stRadio > div {flex-direction: row;}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------
# 2. 데이터 처리 엔진
# -----------------------------------------------------------
def parse_text_data(text_data):
    try:
        lines = text_data.strip().split('\n')
        x_scale, y_scale = 1.0, 1.0
        
        for line in lines[:20]:
            if "X Unit" in line and "KiloHertz" in line: x_scale = 1000.0
            if "Y Unit" in line:
                if "MilliVolt" in line: y_scale = 1e-6
                elif "MicroVolt" in line: y_scale = 1e-12
                elif "NanoVolt" in line: y_scale = 1e-18
        
        data_lines = [line for line in lines if line.strip() and (line.strip()[0].isdigit() or line.strip().startswith('.'))]
        df = pd.read_csv(io.StringIO('\n'.join(data_lines)), sep='\t', header=None)
        if df.shape[1] < 2: df = pd.read_csv(io.StringIO('\n'.join(data_lines)), sep='\s+', header=None)
        if df.shape[1] > 2: df = df.iloc[:, :2]
        
        df.columns = ['Hz', 'Val']
        df['Hz'] = df['Hz'] * x_scale
        df['Val'] = df['Val'] * y_scale
        return df.sort_values('Hz')
    except: return None

def interpolate_data(df_floor, df_afm):
    min_hz = max(df_floor['Hz'].min(), df_afm['Hz'].min())
    max_hz = min(df_floor['Hz'].max(), df_afm['Hz'].max())
    if min_hz == 0: min_hz = 0.1
    common_freq = np.linspace(min_hz, max_hz, 3000)
    f_floor = interp1d(df_floor['Hz'], df_floor['Val'], kind='linear', fill_value="extrapolate")
    f_afm = interp1d(df_afm['Hz'], df_afm['Val'], kind='linear', fill_value="extrapolate")
    return common_freq, f_floor(common_freq), f_afm(common_freq)

def convert_units(psd_volt, sensitivity, gain):
    return (np.sqrt(psd_volt) / (sensitivity * gain)) * 1e6

def calculate_rms(freq, asd_values):
    return np.sqrt(np.trapz(y=asd_values**2, x=freq))

def calculate_step_analysis(freq, asd_floor, asd_afm, step=40, limit=480):
    results = []
    mask_100 = (freq >= 0) & (freq <= 100)
    if np.any(mask_100):
        rms_floor_100 = calculate_rms(freq[mask_100], asd_floor[mask_100])
        rms_afm_100 = calculate_rms(freq[mask_100], asd_afm[mask_100])
        ratio_100 = rms_afm_100 / rms_floor_100 if rms_floor_100 > 0 else 0
        results.append({
            "Frequency Band": "0~100 Hz (Spec)",
            "Floor RMS (µG)": rms_floor_100,
            "AFM RMS (µG)": rms_afm_100,
            "Ratio": ratio_100,
            "Status": "PASS" if ratio_100 <= 0.1 else "FAIL",
            "IsSpec": True
        })

    for start_f in range(0, int(limit), step):
        end_f = start_f + step
        mask = (freq >= start_f) & (freq < end_f)
        if np.any(mask):
            rms_floor = calculate_rms(freq[mask], asd_floor[mask])
            rms_afm = calculate_rms(freq[mask], asd_afm[mask])
            ratio = rms_afm / rms_floor if rms_floor > 0 else 0
            results.append({
                "Frequency Band": f"{start_f}~{end_f} Hz",
                "Floor RMS (µG)": rms_floor,
                "AFM RMS (µG)": rms_afm,
                "Ratio": ratio,
                "Status": "Good" if ratio < 1.0 else "Check",
                "IsSpec": False
            })
    return pd.DataFrame(results)

def generate_insights(freq, gain_db):
    insights = []
    if np.any((freq >= 1) & (freq <= 10) & (gain_db > 3)):
        insights.append("⚠️ **[저주파 공진]** 1~10Hz 대역 증폭 감지. 제진대 고유 진동수 확인 필요.")
    if np.any((freq >= 58) & (freq <= 62) & (gain_db > 10)):
        insights.append("⚡ **[전기 노이즈]** 60Hz 전원 노이즈 유입 의심.")
    if np.any((freq >= 290) & (freq <= 310) & (gain_db > 15)):
        insights.append("🔊 **[설비 소음]** 300Hz 대역(Fan/Motor) 진동 유입 의심.")
    if not insights:
        insights.append("✅ **[양호]** 특이한 노이즈 패턴 없음.")
    return insights

def create_excel_download(equipment_results, df_step_current=None):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        if len(equipment_results) > 0:
            comp_data = []
            for eq_name, eq_data in equipment_results.items():
                peak_idx = np.argmax(eq_data['asd_afm'])
                overall_rms = calculate_rms(eq_data['freq'], eq_data['asd_afm'])
                comp_data.append({
                    "Equipment": eq_name,
                    "0~100Hz Ratio": eq_data['spec_ratio'],
                    "Spec Status": eq_data['spec_status'],
                    "Peak Freq (Hz)": eq_data['freq'][peak_idx],
                    "Peak Level (µG)": eq_data['asd_afm'][peak_idx],
                    "Overall RMS (µG)": overall_rms
                })
            df_summary = pd.DataFrame(comp_data)
            df_summary.to_excel(writer, sheet_name='Equipment Summary', index=False)
        
        if df_step_current is not None:
            df_step_current.to_excel(writer, sheet_name='Current Step Analysis', index=False)
        
        for eq_name, eq_data in equipment_results.items():
            df_eq = pd.DataFrame({
                'Frequency (Hz)': eq_data['freq'],
                'Floor ASD (µG/√Hz)': eq_data['asd_floor'],
                'AFM ASD (µG/√Hz)': eq_data['asd_afm']
            })
            sheet_name = eq_name[:31].replace('/', '-').replace('\\', '-')
            df_eq.to_excel(writer, sheet_name=sheet_name, index=False)
    output.seek(0)
    return output

# -----------------------------------------------------------
# 3. 메인 UI
# -----------------------------------------------------------
if 'analyzed_data' not in st.session_state:
    st.session_state.analyzed_data = None
if 'equipment_results' not in st.session_state:
    st.session_state.equipment_results = {}
if 'current_equipment' not in st.session_state:
    st.session_state.current_equipment = "Equipment 1"

with st.sidebar:
    st.header("Settings")
    st.subheader("Equipment")
    
    is_saved = st.session_state.current_equipment in st.session_state.equipment_results
    status_emoji = "💾" if is_saved else "📝"
    status_text = "Saved" if is_saved else "Not Saved"
    st.info(f"{status_emoji} **Current:** {st.session_state.current_equipment} ({status_text})")
    
    col_eq1, col_eq2 = st.columns([3, 1])
    with col_eq1:
        new_equipment = st.text_input("Equipment Name", value=st.session_state.current_equipment, key="eq_name", label_visibility="collapsed")
    with col_eq2:
        if st.button("➕", help="Add/Switch Equipment"):
            st.session_state.current_equipment = new_equipment
            st.rerun()
    
    if st.session_state.equipment_results:
        eq_list = list(st.session_state.equipment_results.keys())
        st.success(f"📋 **Saved Equipment ({len(eq_list)}):**\n" + "\n".join([f"- {eq}" for eq in eq_list]))
        
        col_del1, col_del2 = st.columns([3, 1])
        with col_del1:
            eq_to_delete = st.selectbox("Select to Delete", options=eq_list, key="eq_delete", label_visibility="collapsed")
        with col_del2:
            if st.button("➖", help="Delete Selected Equipment", type="secondary"):
                if eq_to_delete in st.session_state.equipment_results:
                    del st.session_state.equipment_results[eq_to_delete]
                    if eq_to_delete == st.session_state.current_equipment:
                        st.session_state.current_equipment = "Equipment 1"
                    st.rerun()
        
        if st.button("Clear All Equipment", help="Delete all analyzed data"):
            st.session_state.equipment_results = {}
            st.session_state.analyzed_data = None
            st.session_state.current_equipment = "Equipment 1"
            st.rerun()
    
    st.divider()
    st.subheader("Frequency Limit")
    x_range = st.slider("Max Frequency (Hz)", 100, 1000, 480, 20)

    with st.expander("📡 Sensor & Standard", expanded=True):
        sensitivity = st.number_input("Sensitivity (V/g)", value=10.0)
        amp_gain = st.number_input("Amp Gain (x)", value=10.0, min_value=0.1, step=0.1)
        show_vc = st.checkbox("VC-Curve Overlay", value=True)
        vc_select = st.multiselect("Standards", list(VC_CRITERIA.keys()), default=["VC-D", "VC-E"])

    floor_input = st.text_area("1. Floor Data (Aux 3)", height=150)
    afm_input = st.text_area("2. AFM Data (Aux 2)", height=150)
    
    if st.button("Analyze Data", type="primary", use_container_width=True):
        if floor_input and afm_input:
            with st.spinner("Processing..."):
                df_floor = parse_text_data(floor_input)
                df_afm = parse_text_data(afm_input)
                
                if df_floor is not None and df_afm is not None:
                    st.session_state.analyzed_data = {'df_floor': df_floor, 'df_afm': df_afm}
                    
                    freq_full, raw_floor, raw_afm = interpolate_data(df_floor, df_afm)
                    mask = (freq_full <= x_range) & (freq_full > 0)
                    freq, raw_floor_m, raw_afm_m = freq_full[mask], raw_floor[mask], raw_afm[mask]
                    asd_floor = convert_units(raw_floor_m, sensitivity, amp_gain)
                    asd_afm = convert_units(raw_afm_m, sensitivity, amp_gain)
                    gain_db = 10 * np.log10(np.maximum(raw_afm_m, 1e-20) / np.maximum(raw_floor_m, 1e-20))
                    
                    df_step = calculate_step_analysis(freq, asd_floor, asd_afm, step=40, limit=x_range)
                    spec_row = df_step[df_step['IsSpec'] == True].iloc[0]
                    peak_idx = np.argmax(asd_afm)
                    
                    st.session_state.equipment_results[st.session_state.current_equipment] = {
                        'freq': freq, 'asd_floor': asd_floor, 'asd_afm': asd_afm, 'gain_db': gain_db,
                        'spec_ratio': spec_row['Ratio'], 'spec_status': spec_row['Status'],
                        'peak_freq': freq[peak_idx], 'peak_level': asd_afm[peak_idx], 'df_step': df_step,
                        'settings': {'sensitivity': sensitivity, 'amp_gain': amp_gain, 'x_range': x_range}
                    }
                    
                    total_equipment = len(st.session_state.equipment_results)
                    st.success(f"✅ **Analysis Complete!**\n\n"
                              f"📊 Equipment: **{st.session_state.current_equipment}**\n"
                              f"💾 Saved to database ({total_equipment} total)\n"
                              f"✓ Spec Status: **{spec_row['Status']}** (Ratio: {spec_row['Ratio']:.3f})")
                    st.rerun()
                else:
                    st.error("데이터 형식을 확인해주세요.")
        else:
            st.warning("데이터를 입력해주세요.")

    st.divider()
    st.caption("Vibration Analyzer Pro v4.3")

st.title("📉 Vibration Insight: Engineering Dashboard")

if st.session_state.analyzed_data is not None:
    data = st.session_state.analyzed_data
    df_floor, df_afm = data['df_floor'], data['df_afm']
    freq_full, raw_floor, raw_afm = interpolate_data(df_floor, df_afm)
    mask = (freq_full <= x_range) & (freq_full > 0)
    freq, raw_floor, raw_afm = freq_full[mask], raw_floor[mask], raw_afm[mask]
    asd_floor = convert_units(raw_floor, sensitivity, amp_gain)
    asd_afm = convert_units(raw_afm, sensitivity, amp_gain)
    gain_db = 10 * np.log10(np.maximum(raw_afm, 1e-20) / np.maximum(raw_floor, 1e-20))
    df_step = calculate_step_analysis(freq, asd_floor, asd_afm, step=40, limit=x_range)
    peak_idx, peak_freq, peak_level = np.argmax(asd_afm), freq[np.argmax(asd_afm)], asd_afm[np.argmax(asd_afm)]
    
    if st.button("📥 Download All Results (Excel)", help="Download all equipment analysis results"):
        excel_data = create_excel_download(st.session_state.equipment_results, df_step)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(label="💾 Download Excel File", data=excel_data,
                          file_name=f"Vibration_Analysis_{timestamp}.xlsx",
                          mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    
    st.subheader("📊 Analysis Summary")
    m1, m2, m3, m4 = st.columns(4)
    spec_row = df_step[df_step['IsSpec'] == True].iloc[0]
    spec_ratio, spec_status = spec_row['Ratio'], spec_row['Status']
    m1.metric("100Hz Ratio (Spec)", f"{spec_ratio:.3f}", f"{spec_status} (Limit 0.1)", 
              delta_color="normal" if spec_status == "PASS" else "inverse")
    max_gain_idx = np.argmax(gain_db)
    m2.metric("Peak Gain (Max)", f"{gain_db[max_gain_idx]:.1f} dB", f"@ {freq[max_gain_idx]:.1f} Hz", delta_color="inverse")
    m3.metric("Max Vibration (AFM)", f"{peak_level:.1f} µG", f"@ {peak_freq:.1f} Hz")
    m4.metric("Freq Range", f"~{x_range} Hz", f"Step: 40Hz")
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Combined Analysis", "📈 VC-Curve Detail", "📋 Raw Data", "🔀 Equipment Comparison"])

    with tab1:
        with st.expander("📊 **Graph Guide**", expanded=False):
            st.markdown("""
            **📈 (A) Transmissibility (Gain in dB):**  
            제진대의 진동 차단 성능을 나타냅니다. 0dB 이하는 진동이 감소, 0dB 이상은 진동이 증폭되었음을 의미합니다.
            
            **🌊 (B) Vibration Spectrum (ASD):**  
            주파수별 진동 세기(µG/√Hz)를 보여줍니다. Floor(바닥)와 AFM(장비 상단)의 진동 수준을 비교합니다.  
            Peak 마커는 최대 진동이 발생하는 주파수를 표시합니다.
            
            **📉 (C) Ratio Trend (AFM/Floor RMS):**  
            40Hz 구간별 RMS 비율을 나타냅니다. 1.0 이하면 제진대가 해당 주파수를 효과적으로 차단하고 있음을 의미합니다.
            """)
        
        c_opt1, c_opt2 = st.columns([2, 5])
        with c_opt1:
            fig.update_yaxes(title_text="Ratio (AFM/Floor)", row=3, col=1)
            
            st.plotly_chart(fig, use_container_width=True)

        with col_table:
            st.markdown("##### 📋 Step Analysis (RMS)")
            df_display = df_step[['Frequency Band', 'Floor RMS (µG)', 'AFM RMS (µG)', 'Ratio', 'Status']].copy()
            
            def highlight_row(row):
                if "Spec" in row['Frequency Band']:
                    return [f'background-color: #e3f2fd; color: black; font-weight: bold' for _ in row]
                bg = '#ffebee' if row['Ratio'] > 1.0 else '#ffffff'
                return [f'background-color: {bg}; color: black; font-weight: normal' for _ in row]
            
            st.dataframe(df_display.style.apply(highlight_row, axis=1)
                        .format({"Floor RMS (µG)": "{:.1f}", "AFM RMS (µG)": "{:.1f}", "Ratio": "{:.3f}"}),
                        height=800, use_container_width=True, hide_index=True)

    with tab2:
        fig_vc = go.Figure()
        fig_vc.add_trace(go.Scatter(x=freq, y=asd_floor, mode='lines', name='Floor', line=dict(color='#1f77b4', width=1.5)))
        fig_vc.add_trace(go.Scatter(x=freq, y=asd_afm, mode='lines', name='AFM', line=dict(color='#d62728', width=2)))
        fig_vc.add_trace(go.Scatter(x=[peak_freq], y=[peak_level], mode='markers+text',
                                    marker=dict(size=12, color='red', symbol='star'),
                                    text=[f"{peak_level:.1f}µG @ {peak_freq:.1f}Hz"],
                                    textposition="top center", showlegend=False))
        
        if show_vc:
            for key in vc_select:
                spec = VC_CRITERIA[key]
                acc_limit = spec['val'] * (2 * np.pi * freq) * 0.10197
                fig_vc.add_trace(go.Scatter(x=freq, y=acc_limit, name=key, 
                                            line=dict(color=spec['color'], dash='dash', width=1), opacity=0.7))
        
        fig_vc.update_layout(title="<b>Vibration Spectrum (Detail)</b>", 
                            xaxis_title="Frequency (Hz)", yaxis_title="ASD (µG/√Hz)",
                            xaxis_type=axis_type, yaxis_type=axis_type, height=600, hovermode="x unified")
        fig_vc.update_xaxes(range=x_range_param)
        st.plotly_chart(fig_vc, use_container_width=True)

    with tab3:
        st.markdown("### 📋 Data Inspection (Raw & Converted)")
        def prepare_display_df(df_raw, sens, gain):
            df_disp = df_raw.copy()
            df_disp['ASD'] = convert_units(df_disp['Val'], sens, gain)
            df_disp.columns = ['Frequency (Hz)', 'Raw PSD (V²/Hz)', 'Converted ASD (µG/√Hz)']
            return df_disp

        df_floor_show = prepare_display_df(df_floor, sensitivity, amp_gain)
        df_afm_show = prepare_display_df(df_afm, sensitivity, amp_gain)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**1. Floor Data**")
            st.dataframe(df_floor_show, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**2. AFM Data**")
            st.dataframe(df_afm_show, use_container_width=True, hide_index=True)

    with tab4:
        st.markdown("### 🔀 Equipment Comparison")
        
        with st.expander("📊 **Comparison Graph Guide**", expanded=False):
            st.markdown("""
            **🔵 Floor Comparison:**  
            각 장비가 설치된 바닥의 진동 수준을 비교합니다. 바닥 진동이 높으면 제진대 성능이 더 중요합니다.
            
            **🔴 AFM Comparison:**  
            장비 상단(실제 측정 위치)의 진동 수준을 비교합니다. 낮을수록 제진 성능이 우수합니다.  
            VC-Curve는 장비 허용 기준을 나타냅니다.
            
            **🟢 Gain Comparison:**  
            제진대의 주파수별 차단 성능을 비교합니다. 0dB 이하가 많을수록 제진 효과가 좋습니다.
            """)
        
        if len(st.session_state.equipment_results) < 2:
            st.info("⚠️ 최소 2개 이상의 장비를 분석해야 비교가 가능합니다.")
        else:
            selected_eq = st.multiselect("비교할 장비 선택",
                options=list(st.session_state.equipment_results.keys()),
                default=list(st.session_state.equipment_results.keys()))
            
            if len(selected_eq) >= 2:
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
                st.subheader("📊 Spectrum Comparison")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("**Floor Comparison**")
                    fig_floor_comp = go.Figure()
                    for idx, eq_name in enumerate(selected_eq):
                        eq_data = st.session_state.equipment_results[eq_name]
                        fig_floor_comp.add_trace(go.Scatter(x=eq_data['freq'], y=eq_data['asd_floor'], name=eq_name,
                                                           line=dict(color=colors[idx % len(colors)], width=2)))
                    fig_floor_comp.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="Floor ASD (µG/√Hz)",
                                                xaxis_type=axis_type, yaxis_type=axis_type, height=400, hovermode="x unified")
                    st.plotly_chart(fig_floor_comp, use_container_width=True)
                
                with col2:
                    st.markdown("**AFM Comparison**")
                    fig_afm_comp = go.Figure()
                    for idx, eq_name in enumerate(selected_eq):
                        eq_data = st.session_state.equipment_results[eq_name]
                        fig_afm_comp.add_trace(go.Scatter(x=eq_data['freq'], y=eq_data['asd_afm'], name=eq_name,
                                                          line=dict(color=colors[idx % len(colors)], width=2)))
                    if show_vc:
                        for key in vc_select:
                            spec = VC_CRITERIA[key]
                            freq_ref = st.session_state.equipment_results[selected_eq[0]]['freq']
                            acc_limit = spec['val'] * (2 * np.pi * freq_ref) * 0.10197
                            fig_afm_comp.add_trace(go.Scatter(x=freq_ref, y=acc_limit, name=key,
                                                             line=dict(color=spec['color'], dash='dash', width=1), opacity=0.5))
                    fig_afm_comp.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="AFM ASD (µG/√Hz)",
                                              xaxis_type=axis_type, yaxis_type=axis_type, height=400, hovermode="x unified")
                    st.plotly_chart(fig_afm_comp, use_container_width=True)
                
                with col3:
                    st.markdown("**Gain Comparison**")
                    fig_gain_comp = go.Figure()
                    for idx, eq_name in enumerate(selected_eq):
                        eq_data = st.session_state.equipment_results[eq_name]
                        fig_gain_comp.add_trace(go.Scatter(x=eq_data['freq'], y=eq_data['gain_db'], name=eq_name,
                                                           line=dict(color=colors[idx % len(colors)], width=2)))
                    fig_gain_comp.add_hline(y=0, line_dash="solid", line_color="gray", opacity=0.5)
                    fig_gain_comp.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="Gain (dB)",
                                               xaxis_type=axis_type, height=400, hovermode="x unified")
                    st.plotly_chart(fig_gain_comp, use_container_width=True)
                
                st.subheader("📋 Equipment Comparison Table")
                comp_data = []
                for eq_name in selected_eq:
                    eq_data = st.session_state.equipment_results[eq_name]
                    overall_rms = calculate_rms(eq_data['freq'], eq_data['asd_afm'])
                    comp_data.append({
                        "Equipment": eq_name,
                        "0~100Hz Ratio": f"{eq_data['spec_ratio']:.3f}",
                        "Spec Status": eq_data['spec_status'],
                        "Peak Freq (Hz)": f"{eq_data['peak_freq']:.1f}",
                        "Peak Level (µG)": f"{eq_data['peak_level']:.1f}",
                        "Overall RMS (µG)": f"{overall_rms:.1f}"
                    })
                st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)
                
                st.subheader("📊 Spec Ratio Comparison (0~100Hz)")
                eq_names = [d["Equipment"] for d in comp_data]
                ratios = [float(d["0~100Hz Ratio"]) for d in comp_data]
                bar_colors = ['#2ca02c' if r <= 0.1 else '#d62728' for r in ratios]
                
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(x=eq_names, y=ratios, marker_color=bar_colors,
                                        text=[f"{r:.3f}" for r in ratios], textposition='outside'))
                fig_bar.add_hline(y=0.1, line_dash="dash", line_color="red", 
                                 annotation_text="Spec Limit (0.1)", annotation_position="top right")
                fig_bar.update_layout(xaxis_title="Equipment", yaxis_title="Ratio (AFM/Floor RMS)", height=400)
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.warning("⚠️ 비교를 위해 최소 2개 장비를 선택하세요.")

    st.divider()
    st.subheader("🩺 AI Diagnostics")
    insights = generate_insights(freq, gain_db)
    for msg in insights:
        if "양호" in msg: st.success(msg, icon="✅")
        elif "전기" in msg or "공진" in msg: st.warning(msg, icon="⚠️")
        else: st.error(msg, icon="🚨")
else:
    st.info("👈 사이드바에 데이터를 입력하고 분석 버튼을 눌러주세요.")