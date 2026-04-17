import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
import matplotlib.image as mpimg
import os

# ==========================================
# 1. Constantes Físicas e do Material (GaAs)
# ==========================================
q = 1.602e-19       
h = 6.626e-34       
hbar = h / (2 * np.pi)
m0 = 9.109e-31      
kb = 1.38e-23       
eps0 = 8.854e-12    

T = 300             
Eg_eV = 1.43        
Eg = Eg_eV * q      
eps_r = 12.9        
eps = eps_r * eps0

mc = 0.067 * m0     
mlh = 0.082 * m0    
mhh = 0.51 * m0     
mglobal = np.sqrt(mc * mlh)
mv_dos = (mlh**(1.5) + mhh**(1.5))**(2/3)

Nc = 2 * ((2 * np.pi * mc * kb * T) / h**2)**1.5
Nv = 2 * ((2 * np.pi * mv_dos * kb * T) / h**2)**1.5

# ==========================================
# 2. Motor de Cálculo Numérico
# ==========================================
def calculate_J(Na_cm3, Nd_cm3, model_type):
    Na = Na_cm3 * 1e6
    Nd = Nd_cm3 * 1e6
    
    if model_type == 'Joyce-Dixon':
        n_c = Nd / Nc
        n_v = Na / Nv
        dE_Fn = kb * T * (np.log(n_c) + n_c / np.sqrt(8))
        dE_Fp = kb * T * (np.log(n_v) + n_v / np.sqrt(8))
    else: 
        dE_Fn = (hbar**2 / (2 * mc)) * (3 * np.pi**2 * Nd)**(2/3)
        dE_Fp = (hbar**2 / (2 * mv_dos)) * (3 * np.pi**2 * Na)**(2/3)
        
    Vbi = Eg_eV + (dE_Fn / q) + (dE_Fp / q)
    
    Vapp_vec = np.linspace(0, 0.3, 40)
    J_vec = np.zeros_like(Vapp_vec)
    
    for iv, Vapp in enumerate(Vapp_vec):
        Vtotal = Vbi - Vapp
        if Vtotal <= 0: continue
            
        W = np.sqrt(2 * eps * Vtotal * (Na + Nd) / (q * Na * Nd))
        Wn = W * Na / (Na + Nd)
        
        E_max = Vtotal * q - Eg
        if E_max <= 0: continue
            
        NumE = 60 
        E_vec = np.linspace(1e-5 * q, E_max - 1e-5 * q, NumE)
        T_E = np.zeros_like(E_vec)
        N_E = np.zeros_like(E_vec)
        
        Fn = dE_Fn
        Fp = Vtotal * q - Eg - dE_Fp
        
        for ie, E in enumerate(E_vec):
            val1 = E * 2 * eps / (q**2 * Nd)
            val2 = (Vtotal * q - (E + Eg)) * 2 * eps / (q**2 * Na)
            if val1 < 0 or val2 < 0: continue
            
            x1 = np.sqrt(val1)
            x2 = W - np.sqrt(val2)
            
            if x1 >= x2: continue
            
            x_tun = np.linspace(x1, x2, 60)
            mask_n = x_tun <= Wn
            
            Ecx = np.empty_like(x_tun)
            Ecx[mask_n] = q**2 * Nd * x_tun[mask_n]**2 / (2 * eps)
            Ecx[~mask_n] = Vtotal * q - q**2 * Na * (W - x_tun[~mask_n])**2 / (2 * eps)
            Evx = Ecx - Eg
            
            Egap1 = np.maximum(0, Ecx - E)
            Egap2 = np.maximum(0, E - Evx)
            
            numerador = Eg * Egap1 * Egap2
            denominador = (Egap2 / np.sqrt(mc) + Egap1 / np.sqrt(mlh))**2
            
            valid = denominador > 0
            k_imag = np.zeros_like(x_tun)
            k_imag[valid] = (np.sqrt(2) / hbar) * np.sqrt(numerador[valid] / denominador[valid])
            
            integral_k = np.trapz(k_imag, x_tun)
            T_E[ie] = np.exp(-2 * integral_k)
            
            arg_n = (Fn - E) / (kb * T)
            arg_p = (Fp - E) / (kb * T)
            termo_n = np.log1p(np.exp(arg_n)) if arg_n < 500 else arg_n
            termo_p = np.log1p(np.exp(arg_p)) if arg_p < 500 else arg_p
            
            N_E[ie] = (4 * np.pi * mglobal * kb * T / h**2) * (termo_n - termo_p)
            
        J_vec[iv] = (q / h) * np.trapz(N_E * T_E, E_vec)
        
    return Vapp_vec, J_vec / 10.0  

# ==========================================
# 3. Construção da Interface Gráfica (App)
# ==========================================
fig = plt.figure(figsize=(15, 7))

# Layout Ajustado para evitar sobreposições
ax1 = plt.axes([0.05, 0.35, 0.40, 0.55])
ax2 = plt.axes([0.53, 0.35, 0.43, 0.55])

init_Nd_log = np.log10(4.22e18)
init_Na_log = np.log10(3e19)
init_model = 'Semi-metálico'

# --- Configuração do Plot J-V ---
v_init, j_init = calculate_J(10**init_Na_log, 10**init_Nd_log, init_model)
line, = ax1.plot(v_init, j_init, lw=2, color='darkblue')

ax1.axhline(y=30, color='red', linestyle='--', alpha=0.7)
ax1.text(0.005, 31, "Mínimo para célula solar", color='red', fontsize=10, va='bottom', weight='bold')

ax1.set_title('Calculadora J-V de Diodo Túnel (GaAs)')
ax1.set_xlabel('Voltagem (V)')
ax1.set_ylabel('Densidade de Corrente (mA/cm²)')
ax1.grid(True)
ax1.set_xlim(0, 0.3)
initial_ymax = max(np.max(j_init) * 1.2, 40)
ax1.set_ylim(0, initial_ymax)

# --- Configuração do Plot Óptico (BGN e Espectro) ---
# Força a busca da imagem na mesma pasta do script
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
image_path = os.path.join(script_dir, 'AM15g.png')

if os.path.exists(image_path):
    img = mpimg.imread(image_path)
    ax2.imshow(img)
    ax2.axis('off')
    ax2.set_title('Bandgap Narrowing vs Espectro Solar', fontsize=12, weight='bold')

    Nd_val_init = 10**init_Nd_log
    Na_val_init = 10**init_Na_log
    dEg_n_init = 1.6e-8 * (Nd_val_init)**(1/3)
    dEg_p_init = 1.6e-8 * (Na_val_init)**(1/3)
    eg_eff_init = Eg_eV - (dEg_n_init + dEg_p_init)

    wav_to_px = lambda w: 109 + (w / 2.0) * 722

    lambda_bulk = 1.2398 / Eg_eV
    x_bulk = wav_to_px(lambda_bulk)
    ax2.axvline(x=x_bulk, color='green', linestyle='-', lw=2.5, alpha=0.8)
    ax2.text(x_bulk - 8, 120, f'GaAs Top Cell\n(1.43 eV)', color='green', rotation=90, va='top', ha='right', fontsize=10, weight='bold')

    lambda_eff_init = 1.2398 / eg_eff_init
    x_eff_init = wav_to_px(lambda_eff_init)
    dynamic_line = ax2.axvline(x=x_eff_init, color='red', linestyle='--', lw=2.5)
    dynamic_text = ax2.text(x_eff_init + 8, 120, f'Diodo Túnel\n({eg_eff_init:.3f} eV)', color='red', rotation=90, va='top', ha='left', fontsize=10, weight='bold')
else:
    ax2.text(0.5, 0.5, f"ERRO: Imagem 'AM15g.png' não encontrada em:\n{script_dir}", 
             ha='center', va='center', color='red', fontsize=10)
    ax2.axis('off')

# --- Controles (Sliders e Checkboxes) ---
# Checkboxes isolados no canto inferior esquerdo
ax_radio = plt.axes([0.05, 0.08, 0.18, 0.15], facecolor='lightgrey')
radio = RadioButtons(ax_radio, ('Joyce-Dixon', 'Semi-metálico'), active=1)

# Sliders empurrados mais para a direita (0.40) para o texto (Dopagem...) não colidir com o checkbox
ax_Nd = plt.axes([0.40, 0.18, 0.45, 0.03], facecolor='lightgoldenrodyellow')
ax_Na = plt.axes([0.40, 0.10, 0.45, 0.03], facecolor='lightgoldenrodyellow')
slider_Nd = Slider(ax_Nd, 'Dopagem Nd ($cm^{-3}$)', 18.0, 20.0, valinit=init_Nd_log)
slider_Na = Slider(ax_Na, 'Dopagem Na ($cm^{-3}$)', 18.0, 20.0, valinit=init_Na_log)

slider_Nd.valtext.set_text(f'{10**init_Nd_log:.2e}')
slider_Na.valtext.set_text(f'{10**init_Na_log:.2e}')

# --- Função de Atualização Global ---
def update(val):
    Nd_val = 10**slider_Nd.val
    Na_val = 10**slider_Na.val
    
    slider_Nd.valtext.set_text(f'{Nd_val:.2e}')
    slider_Na.valtext.set_text(f'{Na_val:.2e}')
    
    model = radio.value_selected
    v, j = calculate_J(Na_val, Nd_val, model)
    line.set_ydata(j)
    line.set_xdata(v)
    
    cur_xlim = ax1.get_xlim()
    cur_ylim = ax1.get_ylim()
    update_axes = False
    
    max_v = np.max(v) if len(v) > 0 else 0.3
    max_j = np.max(j) if len(j) > 0 else 0.1
    
    new_xlim = cur_xlim
    new_ylim = cur_ylim
    
    if max_j > cur_ylim[1] * 0.95 or max_j < cur_ylim[1] * 0.1:
        new_ymax = max(max_j * 1.5, 40)
        new_ylim = (0, new_ymax)
        update_axes = True
        
    if max_v > cur_xlim[1] * 0.95 or max_v < cur_xlim[1] * 0.5:
        new_xmax = max(max_v * 1.2, 0.3)
        new_xlim = (0, new_xmax)
        update_axes = True
        
    if update_axes:
        ax1.set_xlim(new_xlim)
        ax1.set_ylim(new_ylim)
        
    if os.path.exists(image_path):
        dEg_n = 1.6e-8 * (Nd_val)**(1/3)
        dEg_p = 1.6e-8 * (Na_val)**(1/3)
        eg_eff = Eg_eV - (dEg_n + dEg_p)
        
        lambda_eff = 1.2398 / eg_eff
        x_eff = wav_to_px(lambda_eff)
        
        dynamic_line.set_xdata([x_eff, x_eff])
        dynamic_text.set_position((x_eff + 8, 120))
        dynamic_text.set_text(f'Diodo Túnel\n({eg_eff:.3f} eV)')

    fig.canvas.draw_idle()

slider_Nd.on_changed(update)
slider_Na.on_changed(update)
radio.on_clicked(update)

plt.show()