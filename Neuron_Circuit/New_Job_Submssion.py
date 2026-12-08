import numpy as np
import cirq
import cirq_google
import datetime

_STRATIFY_CATEGORIES = [lambda op: len(op.qubits) == 2, lambda op: len(op.qubits) == 1]

def Trotter_Step_Circuit(Number_of_Fock_States, Number_of_Bosonic_Modes, Trotter_Step_Time, Displacement_Coefficent, Spin_Interaction_Coefficent):
    qubits = cirq.LineQubit.range(Number_of_Bosonic_Modes * (Number_of_Fock_States+1))
    circuit = cirq.Circuit()

    for j in range(Number_of_Bosonic_Modes):
        for i in range(0, Number_of_Fock_States-1, 2):
            circuit.append(cirq.ISwapPowGate(exponent=-2*Displacement_Coefficent*Trotter_Step_Time*((i+1)*(2*Number_of_Fock_States-i-1))**0.5/np.pi)(qubits[j*Number_of_Fock_States+i], qubits[j*Number_of_Fock_States+i+1]))

        for i in range(1, Number_of_Fock_States-1, 2):
            circuit.append(cirq.ISwapPowGate(exponent=-2*Displacement_Coefficent*Trotter_Step_Time*((i+1)*(2*Number_of_Fock_States-i-1))**0.5/np.pi)(qubits[j*Number_of_Fock_States+i], qubits[j*Number_of_Fock_States+i+1]))

    for j in range(0, Number_of_Bosonic_Modes-1, 2):
        circuit.append(cirq.ISwapPowGate(exponent=-4*Spin_Interaction_Coefficent*Trotter_Step_Time/np.pi)(qubits[Number_of_Bosonic_Modes*Number_of_Fock_States+j], qubits[Number_of_Bosonic_Modes*Number_of_Fock_States+j+1]))

    for j in range(1, Number_of_Bosonic_Modes-1, 2):
            circuit.append(cirq.ISwapPowGate(exponent=-4*Spin_Interaction_Coefficent*Trotter_Step_Time/np.pi)(qubits[Number_of_Bosonic_Modes*Number_of_Fock_States+j], qubits[Number_of_Bosonic_Modes*Number_of_Fock_States+j+1]))

    for j in range (Number_of_Bosonic_Modes):
         circuit.append(cirq.rx(2*Trotter_Step_Time*Number_of_Fock_States).controlled()(qubits[(j+1)*Number_of_Fock_States-1],qubits[Number_of_Fock_States*Number_of_Bosonic_Modes+j]))

    return circuit, qubits
def Full_Circuit(Trotter_circuit, qubits, Number_of_Bosonic_Modes, Number_of_Fock_States, Number_of_Trotter_Steps):
    circuit = cirq.Circuit()
    for j in range(Number_of_Bosonic_Modes):
        circuit.append(cirq.X(qubits[j*Number_of_Fock_States]))
    circuit.append([Trotter_circuit]*Number_of_Trotter_Steps)
    circuit.append(cirq.measure(*qubits, key='m'))

    return circuit
def Compile_For_Willow(circuit, qubits, Qubit_Mapping):
    Qubit_Map = dict(zip(qubits, Qubit_Mapping))
    circuit = circuit.transform_qubits(Qubit_Map)
    circuit = cirq.optimize_for_target_gateset(circuit, gateset=cirq.CZTargetGateset())
    circuit = cirq.map_operations(circuit, lambda op, _: cirq.CZ(*op.qubits) if isinstance(op.gate, cirq.CZPowGate) and abs(op.gate.exponent) == 1 else op)  # CZ^-1 == CZ
    circuit = cirq.merge_single_qubit_gates_to_phxz(circuit)   # merges per-qubit runs, not per-moment
    circuit = cirq.drop_negligible_operations(circuit)
    circuit = cirq.stratified_circuit(circuit, categories=_STRATIFY_CATEGORIES)
    return cirq.drop_empty_moments(circuit)
def Pauli_Twirl(circuits, Pauli_Twirling_Instances, Number_of_Shots):
    Twirled_Circuits = []
    for circuit in circuits:
        for twirl in range(Pauli_Twirling_Instances):
            Twirled = cirq.transformers.CZGaugeTransformer(circuit)
            Twirled = cirq.merge_single_qubit_moments_to_phxz(Twirled)
            Twirled_Circuits.append(cirq.drop_empty_moments(Twirled))
    Shots_Per_Twirl = Number_of_Shots//Pauli_Twirling_Instances
    return Twirled_Circuits, Shots_Per_Twirl
def Job_To_Quantum_Engine(Project_id, Processor_id, circuits, Number_of_Shots, Number_of_Fock_States, Number_of_Bosonic_Modes, Displacement_Coefficent, Spin_Interaction_Coefficent, Number_of_Trotter_Steps, Total_time, Pauli_Twirling_Instances):
    program_id = f'N{Number_of_Fock_States}L{Number_of_Bosonic_Modes}D{Displacement_Coefficent}J{Spin_Interaction_Coefficent}T{Total_time}Trot{Number_of_Trotter_Steps}-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'.replace('.', 'p')
    job_id = f'Shots{Number_of_Shots}Twirls{Pauli_Twirling_Instances}-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    engine = cirq_google.get_engine(Project_id)
    program = engine.create_program(circuits, program_id)
    program.run_sweep(Processor_id, job_id= job_id, repetitions=Number_of_Shots)
    return program_id, job_id

Project_id= "quantum-neuron-network"
Processor_id = 'WLA1HHPR00V07_5B_MINT'
Number_of_Fock_States = 8
Number_of_Bosonic_Modes = 1
Displacement_Coefficent = 1
Spin_Interaction_Coefficent = 0.125
Trotter_Step_Time = 0.5
Number_of_Trotter_Steps = 40
Number_of_Shots = 2000
# Grid_Configuration = 'cz_104'
Qubit_Mapping = [cirq.GridQubit(6, 6), cirq.GridQubit(7, 6), cirq.GridQubit(8, 6), cirq.GridQubit(8, 5), cirq.GridQubit(9, 5), cirq.GridQubit(9, 4), cirq.GridQubit(10, 4), cirq.GridQubit(10, 5), cirq.GridQubit(10, 6), cirq.GridQubit(9, 6)]
Pauli_Twirling_Instances = 10

Trotter_Circuit, qubits = Trotter_Step_Circuit(Number_of_Fock_States, Number_of_Bosonic_Modes, Trotter_Step_Time, Displacement_Coefficent, Spin_Interaction_Coefficent)
print(Trotter_Circuit)
input('Proceed with this trotter circuit?')
circuits = []
for steps in range(Number_of_Trotter_Steps):
    print(f'Generating timestep circuit {steps}')
    Full_Trotterised_Circuit = Full_Circuit(Trotter_Circuit, qubits, Number_of_Bosonic_Modes, Number_of_Fock_States, steps +1)
    Full_Trotterised_Circuit_Stratified = Compile_For_Willow(Full_Trotterised_Circuit, qubits, Qubit_Mapping)
    circuits.append(Full_Trotterised_Circuit_Stratified)
if Pauli_Twirling_Instances >0:
    print('Twirling circuits')
    circuits, Number_of_Shots = Pauli_Twirl(circuits, Pauli_Twirling_Instances, Number_of_Shots)
program_id, job_id = Job_To_Quantum_Engine(Project_id, Processor_id, circuits, Number_of_Shots, Number_of_Fock_States, Number_of_Bosonic_Modes, Displacement_Coefficent, Spin_Interaction_Coefficent, Number_of_Trotter_Steps, Trotter_Step_Time, Pauli_Twirling_Instances)
print(f"Submitted batch job: program_id = {program_id}, job_id = {job_id}")