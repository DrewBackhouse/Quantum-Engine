import re
import cirq_google
import numpy as np

def Get_Parameters(Program_id, Job_id):
    Parameters = re.match(r'N(\d+)L(\d+)D([\dp]+)J([\dp]+)T([\dp]+)Trot(\d+)-', Program_id)
    Twirl_Match = re.match(r'Shots(\d+)Twirls(\d+)-', Job_id)
    Number_of_Fock_States = int(Parameters.group(1))
    Number_of_Bosonic_Modes = int(Parameters.group(2))
    Trotter_Step_Time = float(Parameters.group(5).replace('p', '.'))
    Number_of_Trotter_Steps = int(Parameters.group(6))
    Pauli_Twirling_Instances = int(Twirl_Match.group(2)) if Twirl_Match else 0
    Circuits_Per_Timestep = max(1, Pauli_Twirling_Instances)
    return Number_of_Trotter_Steps, Circuits_Per_Timestep
def Get_Results(Project_id, Program_id, Job_id):
    engine = cirq_google.get_engine(Project_id) 
    program = engine.get_program(Program_id)
    circuits = program.get_circuits()
    job = program.get_job(Job_id)
    results = job.results()
    results = np.stack([r.measurements['m'].astype(int) for r in results])
    results = results.reshape(Number_of_Trotter_Steps, -1, results.shape[-1])
    return circuits, results
def Unary_Post_Selection(results, Number_of_Fock_States, Number_of_Bosonic_Modes):
    Boson_Results = results[:, :Number_of_Bosonic_Modes*Number_of_Fock_States].reshape(-1, Number_of_Bosonic_Modes, Number_of_Fock_States)     # (shots, modes, Fock states)
    Spin_Results = results[:, Number_of_Bosonic_Modes*Number_of_Fock_States:]     # (shots, modes): spin j is attached to mode j
    Unary_Mask = Boson_Results.sum(axis=2) == 1          # (shots, modes): True if that register has exactly one qubit in |1>, also masks the attached spin
    return Boson_Results, Spin_Results, Unary_Mask
# Update Unary_Post_Selection to output: results (post, selected), survival rates.
def Save_Data():
    # Saves data to output folder to be plotted by compariosn file.
    return 

Project_id = "quantum-neuron-network"
Program_id = 'N8L1D1J0p125T0p5Trot40-20261208-151430'
Job_id = 'Shots200Twirls10-20261208-151430'

Number_of_Trotter_Steps, Circuits_Per_Timestep = Get_Parameters(Program_id, Job_id)
circuits, results = Get_Results(Project_id, Program_id, Job_id)

