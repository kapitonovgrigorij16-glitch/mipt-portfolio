
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk
)


# EARTH CONSTANTS

MU = 398600.4418       
RE = 6378.1363         
J2 = 1.08262668e-3



# ORBITAL MECHANICS


def elements_to_state(a, e, inc, raan, argp, nu):

    p = a * (1 - e**2)

    r_pqw = np.array([
        p * np.cos(nu) / (1 + e * np.cos(nu)),
        p * np.sin(nu) / (1 + e * np.cos(nu)),
        0.0
    ])

    v_pqw = np.sqrt(MU / p) * np.array([
        -np.sin(nu),
        e + np.cos(nu),
        0.0
    ])

    R3_W = np.array([
        [np.cos(raan), -np.sin(raan), 0],
        [np.sin(raan), np.cos(raan), 0],
        [0, 0, 1]
    ])

    R1_i = np.array([
        [1, 0, 0],
        [0, np.cos(inc), -np.sin(inc)],
        [0, np.sin(inc), np.cos(inc)]
    ])

    R3_w = np.array([
        [np.cos(argp), -np.sin(argp), 0],
        [np.sin(argp), np.cos(argp), 0],
        [0, 0, 1]
    ])

    Q = R3_W @ R1_i @ R3_w

    return np.concatenate((
        Q @ r_pqw,
        Q @ v_pqw
    ))



# EQUATIONS OF MOTION


def equations(t, Y, use_j2):

    x, y, z, vx, vy, vz = Y

    r = np.sqrt(x*x + y*y + z*z)

    # Central gravity
    ax = -MU * x / r**3
    ay = -MU * y / r**3
    az = -MU * z / r**3

    # J2 perturbation
    if use_j2:

        factor = (
            1.5 * MU * J2 * RE**2 / r**5
        )

        q = 5 * z**2 / r**2

        ax += factor * x * (q - 1)
        ay += factor * y * (q - 1)
        az += factor * z * (q - 3)

    return [vx, vy, vz, ax, ay, az]



# ORBITAL ELEMENTS FROM STATE VECTOR


def state_to_elements(r_vec, v_vec):

    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)

    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)

    n_vec = np.cross([0, 0, 1], h_vec)
    n = np.linalg.norm(n_vec)

    e_vec = np.cross(v_vec, h_vec) / MU - r_vec / r
    ecc = np.linalg.norm(e_vec)

    energy = v**2 / 2 - MU / r

    if abs(energy) < 1e-14:
        sma = np.inf
    else:
        sma = -MU / (2 * energy)

    inclination = np.arccos(
        np.clip(h_vec[2] / h, -1, 1)
    )

    RAAN = (
        np.arctan2(n_vec[1], n_vec[0])
        if n > 1e-12 else 0.0
    )

    if n > 1e-12 and ecc > 1e-10:

        argp = np.arctan2(
            np.dot(np.cross(n_vec, e_vec), h_vec) / (n * ecc * h),
            np.dot(n_vec, e_vec) / (n * ecc)
        )

    else:
        argp = 0.0

    if ecc > 1e-10:

        nu = np.arctan2(
            np.dot(np.cross(e_vec, r_vec), h_vec) / (ecc * r * h),
            np.dot(e_vec, r_vec) / (ecc * r)
        )

    elif n > 1e-12:

        nu = np.arctan2(
            np.dot(np.cross(n_vec, r_vec), h_vec) / (n * r * h),
            np.dot(n_vec, r_vec) / (n * r)
        )

    else:
        nu = np.arctan2(r_vec[1], r_vec[0])

    return sma, ecc, inclination, RAAN, argp, nu



# MAIN APPLICATION


class OrbitSimulator:

    def __init__(self, root):

        self.root = root
        self.root.title("Earth Orbit Simulator - J2")
        self.root.geometry("1450x900")
        self.root.minsize(1050, 700)

        self.root.configure(bg="#e9edf2")

        self.create_interface()

    
    # INTERFACE
   

    def create_interface(self):

       
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

       
        control = ttk.Frame(main, width=300)
        control.pack(side=tk.LEFT, fill=tk.Y, padx=5)

        control.pack_propagate(False)

        ttk.Label(
            control,
            text="ORBIT PARAMETERS",
            font=("Arial", 15, "bold")
        ).pack(pady=12)

        self.entries = {}

        self.add_input(control, "Semi-major axis a [km]", "7000")
        self.add_input(control, "Eccentricity e", "0.001")
        self.add_input(control, "Inclination i [deg]", "51.6")
        self.add_input(control, "RAAN Ω [deg]", "0")
        self.add_input(control, "Argument of perigee ω [deg]", "0")
        self.add_input(control, "True anomaly ν [deg]", "0")

        ttk.Separator(control).pack(fill=tk.X, pady=10)

        ttk.Label(
            control,
            text="SIMULATION SETTINGS",
            font=("Arial", 12, "bold")
        ).pack(pady=8)

        self.add_input(control, "Duration [hours]", "24")
        self.add_input(control, "Output step [seconds]", "10")

        ttk.Separator(control).pack(fill=tk.X, pady=10)

        self.j2_var = tk.BooleanVar(value=True)
        self.compare_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(
            control,
            text="Include J2 perturbation",
            variable=self.j2_var
        ).pack(anchor="w", pady=5)

        ttk.Checkbutton(
            control,
            text="Compare with two-body orbit",
            variable=self.compare_var
        ).pack(anchor="w", pady=5)

       
        ttk.Button(
            control,
            text="CALCULATE ORBIT",
            command=self.calculate
        ).pack(fill=tk.X, pady=12)

        ttk.Button(
            control,
            text="RESET PARAMETERS",
            command=self.reset
        ).pack(fill=tk.X, pady=3)

        ttk.Separator(control).pack(fill=tk.X, pady=10)

        ttk.Label(
            control,
            text="ORBIT RESULTS",
            font=("Arial", 12, "bold")
        ).pack(pady=5)

        self.result_text = tk.Text(
            control,
            height=12,
            width=35,
            font=("Consolas", 9),
            wrap=tk.WORD
        )

        self.result_text.pack(fill=tk.BOTH, expand=True)

       
        visual = ttk.Frame(main)
        visual.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(visual)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.orbit_tab = ttk.Frame(self.notebook)
        self.elements_tab = ttk.Frame(self.notebook)

        self.notebook.add(
            self.orbit_tab,
            text="3D ORBIT VISUALIZATION"
        )

        self.notebook.add(
            self.elements_tab,
            text="ORBITAL ELEMENTS"
        )

     
        self.fig3d = Figure(figsize=(9, 7), dpi=100)

        self.ax3d = self.fig3d.add_subplot(
            111, projection="3d"
        )

        self.canvas3d = FigureCanvasTkAgg(
            self.fig3d,
            master=self.orbit_tab
        )

        self.canvas3d.get_tk_widget().pack(
            fill=tk.BOTH, expand=True
        )

        toolbar_frame = ttk.Frame(self.orbit_tab)
        toolbar_frame.pack(fill=tk.X)

        self.toolbar = NavigationToolbar2Tk(
            self.canvas3d,
            toolbar_frame
        )

        self.fig_elements = Figure(figsize=(9, 7), dpi=100)

        self.axes_elements = self.fig_elements.subplots(
            3, 2
        )

        self.canvas_elements = FigureCanvasTkAgg(
            self.fig_elements,
            master=self.elements_tab
        )

        self.canvas_elements.get_tk_widget().pack(
            fill=tk.BOTH, expand=True
        )

        self.draw_initial_earth()

  
    # INPUT FIELDS
   

    def add_input(self, parent, label, default):

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=4)

        ttk.Label(
            frame,
            text=label,
            font=("Arial", 9)
        ).pack(anchor="w")

        entry = ttk.Entry(frame)
        entry.pack(fill=tk.X)

        entry.insert(0, default)

        self.entries[label] = entry

    def get_value(self, label):

        return float(self.entries[label].get())

    def reset(self):

        defaults = [
            "7000",
            "0.001",
            "51.6",
            "0",
            "0",
            "0",
            "24",
            "10"
        ]

        for entry, value in zip(
            self.entries.values(), defaults
        ):
            entry.delete(0, tk.END)
            entry.insert(0, value)

        self.j2_var.set(True)
        self.compare_var.set(True)

        self.draw_initial_earth()

        self.result_text.delete("1.0", tk.END)

   
    # INITIAL EARTH
   

    def draw_initial_earth(self):

        self.ax3d.clear()

        u = np.linspace(0, 2*np.pi, 60)
        v = np.linspace(0, np.pi, 40)

        x = RE * np.outer(np.cos(u), np.sin(v))
        y = RE * np.outer(np.sin(u), np.sin(v))
        z = RE * np.outer(np.ones_like(u), np.cos(v))

        self.ax3d.plot_surface(
            x, y, z,
            alpha=0.6
        )

        self.ax3d.set_title(
            "Earth and satellite orbit",
            fontsize=13
        )

        self.ax3d.set_xlabel("X [km]")
        self.ax3d.set_ylabel("Y [km]")
        self.ax3d.set_zlabel("Z [km]")

        self.ax3d.set_box_aspect([1, 1, 1])

        self.canvas3d.draw()

    
    # CALCULATION
   

    def calculate(self):

        try:

            a = self.get_value("Semi-major axis a [km]")
            e = self.get_value("Eccentricity e")
            inc = np.radians(
                self.get_value("Inclination i [deg]")
            )

            raan = np.radians(
                self.get_value("RAAN Ω [deg]")
            )

            argp = np.radians(
                self.get_value("Argument of perigee ω [deg]")
            )

            nu = np.radians(
                self.get_value("True anomaly ν [deg]")
            )

            duration = self.get_value("Duration [hours]")
            dt = self.get_value("Output step [seconds]")

            if a <= 0 or e < 0 or e >= 1:
                raise ValueError(
                    "Invalid semi-major axis or eccentricity."
                )

            if a * (1 - e) <= RE:
                raise ValueError(
                    "Perigee must be above the Earth's surface."
                )

            if not 0 <= self.get_value("Inclination i [deg]") <= 180:
                raise ValueError("Inclination must be between 0 and 180 degrees.")

            if duration <= 0 or dt <= 0:
                raise ValueError(
                    "Duration and step must be positive."
                )

            if dt > duration * 3600:
                raise ValueError(
                    "Output step cannot exceed simulation duration."
                )

            t_end = duration * 3600

            t_eval = np.arange(
                0, t_end, dt
            )

            if len(t_eval) == 0 or t_eval[-1] < t_end:
                t_eval = np.append(t_eval, t_end)

            Y0 = elements_to_state(
                a, e, inc, raan, argp, nu
            )

           
            sol = solve_ivp(
                equations,
                [0, t_end],
                Y0,
                args=(self.j2_var.get(),),
                method="DOP853",
                t_eval=t_eval,
                rtol=1e-10,
                atol=1e-12,
                max_step=dt
            )

            if not sol.success:
                raise RuntimeError(sol.message)

            
            sol_2body = None

            if self.compare_var.get():

                sol_2body = solve_ivp(
                    equations,
                    [0, t_end],
                    Y0,
                    args=(False,),
                    method="DOP853",
                    t_eval=t_eval,
                    rtol=1e-10,
                    atol=1e-12,
                    max_step=dt
                )

                if not sol_2body.success:
                    raise RuntimeError(sol_2body.message)

            self.plot_orbit(sol, sol_2body)
            self.plot_elements(sol)

            self.show_results(sol)

        except ValueError as error:

            messagebox.showerror(
                "Input error",
                str(error)
            )

        except Exception as error:

            messagebox.showerror(
                "Calculation error",
                str(error)
            )

    
    # 3D ORBIT VISUALIZATION
    

    def plot_orbit(self, sol, sol_2body):

        self.ax3d.clear()

       
        u = np.linspace(0, 2*np.pi, 70)
        v = np.linspace(0, np.pi, 50)

        x = RE * np.outer(np.cos(u), np.sin(v))
        y = RE * np.outer(np.sin(u), np.sin(v))
        z = RE * np.outer(np.ones_like(u), np.cos(v))

        self.ax3d.plot_surface(
            x, y, z,
            color="royalblue",
            alpha=0.65,
            edgecolor="none"
        )

       
        X = sol.y[0]
        Y = sol.y[1]
        Z = sol.y[2]

        if self.j2_var.get():
            orbit_label = "Orbit with J2"
        else:
            orbit_label = "Two-body orbit"

        self.ax3d.plot(
            X, Y, Z,
            color="red",
            linewidth=1.8,
            label=orbit_label
        )

        
        if sol_2body is not None:

            self.ax3d.plot(
                sol_2body.y[0],
                sol_2body.y[1],
                sol_2body.y[2],
                linestyle="--",
                color="orange",
                linewidth=1.2,
                label="Two-body reference"
            )

       
        self.ax3d.scatter(
            X[0], Y[0], Z[0],
            color="lime",
            s=55,
            label="Initial position"
        )

        
        self.ax3d.scatter(
            X[-1], Y[-1], Z[-1],
            color="black",
            s=55,
            label="Final position"
        )

       
        max_r = max(
            np.max(np.abs(X)),
            np.max(np.abs(Y)),
            np.max(np.abs(Z)),
            RE
        ) * 1.15

        self.ax3d.set_xlim(-max_r, max_r)
        self.ax3d.set_ylim(-max_r, max_r)
        self.ax3d.set_zlim(-max_r, max_r)

        self.ax3d.set_box_aspect([1, 1, 1])

        self.ax3d.set_xlabel("X [km]")
        self.ax3d.set_ylabel("Y [km]")
        self.ax3d.set_zlabel("Z [km]")

        self.ax3d.set_title(
            "3D Satellite Orbit Around Earth"
        )

        self.ax3d.legend(loc="upper left")

        self.canvas3d.draw()

   
    # ORBITAL ELEMENTS PLOTS
   

    def plot_elements(self, sol):

        t = sol.t / 3600

        elements = np.array([
            state_to_elements(
                sol.y[:3, k],
                sol.y[3:, k]
            )
            for k in range(len(t))
        ])

        a = elements[:, 0]
        e = elements[:, 1]

        inc = np.degrees(elements[:, 2])

        RAAN = np.degrees(
            np.unwrap(elements[:, 3])
        )

        argp = np.degrees(
            np.unwrap(elements[:, 4])
        )

        nu = np.degrees(
            np.unwrap(elements[:, 5])
        )

        data = [
            (a, "Semi-major axis", "a [km]"),
            (e, "Eccentricity", "e"),
            (inc, "Inclination", "i [deg]"),
            (RAAN, "Right Ascension of Ascending Node", "RAAN [deg]"),
            (argp, "Argument of Perigee", "ω [deg]"),
            (nu, "True Anomaly", "ν [deg]")
        ]

        for ax, (values, title, ylabel) in zip(
            self.axes_elements.flat, data
        ):

            ax.clear()

            ax.plot(
                t, values,
                linewidth=1.3
            )

            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Time [hours]")
            ax.set_ylabel(ylabel)
            ax.grid(True)

        self.fig_elements.tight_layout()
        self.canvas_elements.draw()

   
    # NUMERICAL RESULTS
   

    def show_results(self, sol):

        final = state_to_elements(
            sol.y[:3, -1],
            sol.y[3:, -1]
        )

        initial = state_to_elements(
            sol.y[:3, 0],
            sol.y[3:, 0]
        )

        sma, ecc, inc, RAAN, argp, nu = final

        dRAAN = np.degrees(
            np.arctan2(
                np.sin(RAAN - initial[3]),
                np.cos(RAAN - initial[3])
            )
        )

        dargp = np.degrees(
            np.arctan2(
                np.sin(argp - initial[4]),
                np.cos(argp - initial[4])
            )
        )

        self.result_text.delete("1.0", tk.END)

        output = f"""
FINAL ORBIT RESULTS
==========================

Semi-major axis:
{sma:.6f} km

Eccentricity:
{ecc:.8f}

Inclination:
{np.degrees(inc):.6f} deg

RAAN:
{np.degrees(RAAN):.6f} deg

Argument of perigee:
{np.degrees(argp):.6f} deg

True anomaly:
{np.degrees(nu):.6f} deg

--------------------------

RAAN change:
{dRAAN:.6f} deg

Argument of perigee change:
{dargp:.6f} deg

--------------------------

Final position [km]:

X = {sol.y[0, -1]:.3f}
Y = {sol.y[1, -1]:.3f}
Z = {sol.y[2, -1]:.3f}

Final velocity [km/s]:

Vx = {sol.y[3, -1]:.6f}
Vy = {sol.y[4, -1]:.6f}
Vz = {sol.y[5, -1]:.6f}
"""

        self.result_text.insert(
            tk.END, output
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = OrbitSimulator(root)

    root.mainloop()
