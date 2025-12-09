import streamlit as st 
import pandas as pd
import numpy as np
from datetime import date

from config import obtener_universo, DIAS_HAB, TINI_RIESGO
from datos import download_precios, calcular_rendimientos, estadis_anuales
from metricas import resumen_metricas
from markowitz import port_min_varianza, port_sharpe, port_rend_objetivo

st.set_page_config(
    page_title='Proyecto Seminario de Finanzas',
    page_icon='',
    layout='wide',
)


col1, col2 = st.columns([2,1])
with col1:
    st.title('Seminario de Finanzas--Proyecto final')
    st.markdown('#### Integrantes:')
    st.markdown('-Leslie Rocha Herández')
    st.markdown('-Emiliano Romero Alonso')
with col2:
    st.markdown('#### Información rápida 💡')
    st.write('')

st.sidebar.header('⚙️ Configuración Inicial ')
estrategia = st.sidebar.selectbox('Estrategia de inversión:',['Regiones','Sectores EUA'],)
hoy = date.today()
fecha_inicial = date(hoy.year - 5,hoy.month,hoy.day)
fecha_inicial = st.sidebar.date_input(
    'Fecha de Inicio:',
    value=fecha_inicial,
)
fecha_final = st.sidebar.date_input(
    'Fecha de Fin:',
    value=hoy,
)
st.sidebar.markdown('-----')
tasa_libre_anual = st.sidebar.number_input(
    'Tasa libre anual de riesgo',
    min_value=0.0,
    max_value=0.20,
    value=TINI_RIESGO,
    step=0.005,
)
nivel_var = st.sidebar.slider(
    'Nivel de confianza VaR y CVaR:',
    min_value=0.90,
    max_value=0.99,
    value=0.95,
    step=0.01,
)
st.sidebar.markdown('-----')

etfs, pesos_bench = obtener_universo(estrategia)

st.markdown(f'**Estrategia seleccionada:**  {estrategia}')
st.write('**ETFs del Universo:**',','.join(etfs))


precios = download_precios(etfs, fecha_inicial,fecha_final)
if precios.empty:
    st.error('Error al descargar precios. Vuelve a intentarlo')
    st.stop()
rend = calcular_rendimientos(precios,tipo='log')

if rend.empty:
    st.error('No se pueden calcular los rendimientos.')
    st.stop()

media_anual, cov_anual = estadis_anuales(rend, dias_ano=DIAS_HAB)
num_activos = len(etfs)
num_obs = rend.shape[0]

with col2:
    c1,c2,c3 = st.columns(3)
    c1.metric('Activos',num_activos)
    c2.metric('Observaciones',num_obs)
    c3.metric('Dias Hábiles',DIAS_HAB)
    st.markdown('#### Descarga de datos 📥 ')
    st.write(f'Periodo seleccionado: **{fecha_inicial}** a **{fecha_final}**')
tab_datos, tab_arbitrario, tab_optimi, tab_blitter = st.tabs(
    ['🧾 Datos', '🧮 Portafolio arbitrario', '🎯 Markowitz', '⚠️ Black-Litterman']
)

with tab_datos:
    st.markdown('#### Precios históricos')
    st.line_chart(precios)
    
    col_a,col_b = st.columns(2)
    
    with col_a:
        st.markdown('##### Primeros rendimientos diarios')
        st.dataframe(rend.head())
    
    with col_b:
        st.markdown('##### Medias anuales ETFs')
        st.dataframe(media_anual.to_frame(name='Media anual'))
    
    st.markdown("##### Matriz de covarianzas anual")
    st.dataframe(cov_anual)
  

with tab_arbitrario:
    st.subheader('🎛️ Portafolio personalizado')
    st.write('Ajusta los pesos de cada ETF. La suma se ajusta a 1 automáticamente.')
    cols_sliders = st.columns(3)
    raw_data_user = []
    
    for i, ticker in enumerate(etfs):
        col = cols_sliders[i % 3]
        w = col.slider(
            f'Peso inicial {ticker}',
            min_value = 0.0,
            max_value = 1.0,
            value= float(pesos_bench[i]),
            step=0.01,
        )
        raw_data_user.append(w)
    raw_data_user = np.array(raw_data_user,dtype=float)
    if raw_data_user.sum() == 0:
            pesos_port = np.repeat(1/len(etfs),len(etfs))
    else:
            pesos_port = raw_data_user/raw_data_user.sum()
            
    st.markdown('##### Pesos normalizados del portafolio personalizado')
    df_pesos = pd.DataFrame({'Ticker': etfs, 'Peso': pesos_port,}).set_index('Ticker')
    st.dataframe(df_pesos)
    
    metricas_arbi, rend_port_arbi, rend_arbi_bench = resumen_metricas(
        rendimientos=rend,
        pesos_port = pesos_port,
        pesos_bench=pesos_bench,
        tasa_libre_anual=tasa_libre_anual,
        nivel_var=nivel_var,
        dias_ano=DIAS_HAB,
    )
    st.markdown('##### Métricas del portafolio arbitrario')
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    col_m1.metric(
        'Rendimiento anual esperado',
        f"{metricas_arbi['Rendimiento anual esperado']:.2%}"
    )
    col_m2.metric(
        'Volatilidad anual',
        f"{metricas_arbi['Volatilidad anual']:.2%}",
        
    )
    col_m3.metric(
        'Sharpe',
        f"{metricas_arbi['Sharpe']:.2f}",
        
    )
    col_m4.metric(
        'Max Drawdown',
        f"{metricas_arbi['Max Drawdown']:.2%}",
        
    )
    st.dataframe(pd.DataFrame(metricas_arbi, index=['Valor']).T)
    st.markdown('##### Rendimiento acumulado portafolio vs benchmark')
    acum_port = (1 + rend_port_arbi).cumprod()
    acum_bench = (1+ rend_arbi_bench).cumprod()
    df_acum = pd.concat(
        [acum_port.rename('Portafolio'), acum_bench.rename('Benchmark')],
        axis=1,
    )
    st.line_chart(df_acum)

with tab_optimi:
    st.subheader('🧬 Portafolio Markowitz')
    
    tipo_opt = st.selectbox(
        'Tipo de optimización:',
        ['Minima Varianza','Máximo Sharpe','Rendimiento objetivo'],
    )
    rend_obj = None
    if tipo_opt == 'Rendimiento objetivo':
        rend_obj = st.number_input(
            'Rendimiento objetivo anual',
            min_value=-0.50,
            max_value=0.50,
            value=float(media_anual.mean()),
            step=0.01,
        )
    if st.button('Calcular portafolio óptimo'):
        if tipo_opt == 'Minima Varianza':
            w_opt = port_min_varianza(media_anual,cov_anual)
        elif tipo_opt == 'Máximo Sharpe':
            w_opt = port_sharpe(media_anual,cov_anual,tasa_libre_anual)
        else:
            w_opt = port_rend_objetivo(
                media_anual,cov_anual,rend_obj
            )
        w_opt = np.array(w_opt, dtype=float)
        w_opt = w_opt/w_opt.sum()
        
        st.markdown('##### Pesos del portafolio óptimo')
        df_wopt = pd.DataFrame({'Ticker':etfs, 'Peso óptimo':w_opt}).set_index('Ticker')
        st.dataframe(df_wopt)    
        
        metricas_opt, rend_port_opt, rend_bench_opt = resumen_metricas(
            rendimientos=rend,
            pesos_port = w_opt,
            pesos_bench=pesos_bench,
            tasa_libre_anual=tasa_libre_anual,
            nivel_var=nivel_var,
            dias_ano=DIAS_HAB,
        )
        st.markdown('##### Métricas del portafolio óptimo')
                
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Rend. anual esperado",
            f"{metricas_opt['Rendimiento anual esperado']:.2%}",
        )
        c2.metric(
            "Volatilidad anual",
            f"{metricas_opt['Volatilidad anual']:.2%}",
        )
        c3.metric(
            "Sharpe",
            f"{metricas_opt['Sharpe']:.2f}",
        )
        c4.metric(
            "Max Drawdown",
            f"{metricas_opt['Max Drawdown']:.2%}",
        )

        st.dataframe(pd.DataFrame(metricas_opt, index=["Valor"]).T)
        
        st.markdown("##### Rendimiento acumulado: óptimo vs benchmark")
        acum_port_o = (1 + rend_port_opt).cumprod()
        acum_bench_o = (1 + rend_bench_opt).cumprod()
        df_acum_o = pd.concat(
            [acum_port_o.rename("Portafolio óptimo"), acum_bench_o.rename("Benchmark")],
            axis=1,
        )
        st.line_chart(df_acum_o)
        
        st.markdown('##### Distribución de pesos del portafolio óptimo')
        st.bar_chart(df_wopt)

with tab_blitter:
    st.subheader('⚠️ Black-Litterman (en proceso)')
    st.info(
        'Esta sección aún no está implementada.'
    )
