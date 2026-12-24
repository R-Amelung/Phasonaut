import functools
from functools import partial
import jax
from jax import vmap
import jax.numpy as jnp
import numpy as np

    
class SEQsolver:
    def __init__(self):
        self.Hamiltonian = {}
        self.Operators = {}

        self.operator_codes = {}  # Also save all the codes to automatically re-compute them for new spins

        self.N = None
        self.Sx = self.Sy = self.Sz = None

    def init_spins(self, N: int) -> dict:
        # The spin operators are dense 2^N x 2^N matrices, so a full set of 3N of them costs
        # about 3 GB at N=12. The experiment wrappers call this before every measurement, so
        # skip the rebuild when the requested size is already set up.
        if self.N == N and self.Sx is not None:
            return {"message": f"Succcessfully set up spin system for {N} spins"}

        self.N = N

        self.Xop = jnp.array([[0.,1.], [1.,0.]]) # Pauli X as a sparse matrix
        self.Yop = jnp.array([[0,-1j], [1j,0.]])
        self.Zop = jnp.array([[1.,0.], [0.,-1]])

        # Release the previous set *before* building the new one, otherwise both are live at
        # the same time and the peak is twice the steady-state footprint.
        self.Sx = self.Sy = self.Sz = None
        self.Sx, self.Sy, self.Sz = self.produce_XYZ(N)
        
        return {"message": f"Succcessfully set up spin system for {N} spins"}
        
    def operator(self, op, idx, N):
      """
      Produce an operator that has single-qubit operator op acting
      on qubit with index idx, and the rest is identity. N is the total number of qubits.
      idx count starts at 0 and runs up to N-1.
    
      Example: Z_3
      >> operator(Zop,3,10)
    
      Example: X_0 X_2
      >>  operator(Xop,0,10) @ operator(Xop,2,10)
      """
      return jnp.kron(jnp.identity(2**idx), jnp.kron(op, jnp.identity(2**(N-idx-1))))
    
    def expectation(self, psi, op):
      """
      Calculate the expectation value of observable operator op with respect to state psi.
      This takes the real part automatically, assuming op is Hermitean !
      """
      return jnp.real(jnp.sum(jnp.conj(psi) * (op @ psi)))
    
    def produce_XYZ(self, N):
      """
      Return X,Y,Z = a list of all Pauli X operators, all Pauli Y, all Pauli Z,
      for given qubit number N
      """
      return ( [self.operator(self.Xop, idx, N) for idx in range(N)] ,
                [self.operator(self.Yop, idx, N) for idx in range(N)] ,
                [self.operator(self.Zop, idx, N) for idx in range(N)] )

    def calculate_Hamiltonian(self, hamiltonian_code: str) -> jax.Array:
        """
        Internal method for calculating the Hamiltonian from code.
        """
        
        global_dict={"H": None, "Sx": self.Sx, "Sy": self.Sy, "Sz": self.Sz, 'jax':jax, 'jnp': jnp, 'np':np}
        exec(f"N={self.N}\n" + hamiltonian_code, global_dict, None)
        return global_dict["H"]

    def set_operator(self, operator_label:str, operator_code: str) -> dict:
        try:
            H=self.calculate_Hamiltonian(operator_code)
        except Exception as e:
            raise Exception(f"Error in executing provided code. " + f'{e.__class__.__name__}:{e}')
        if H is None:
            raise Exception("Error: Operator H not defined in code.")
        self.Operators[operator_label] = H
        self.operator_codes[operator_label] = operator_code
        return {'result_str': f"Success: Set operator successfully and saved it under the label: {operator_label}."}
        
    def set_Hamiltonian(self, hamiltonian_label:str, hamiltonian_code: str) -> dict:
        try:
            H = self.calculate_Hamiltonian(hamiltonian_code)
        except Exception as e:
            print(f"setHamiltonian: Error in executing provided code: {e}")
            raise Exception(f"Error in executing provided code." + f'{e.__class__.__name__}:{e}')
        if H is None:
            print("Error: Hamiltonian H not defined in code.")
            raise Exception("Error: Hamiltonian H not defined in code.")
        self.Hamiltonian[hamiltonian_label] = H
        
        return {'result_str': f"Success: Set Hamiltonian successfully and saved it under the label: {hamiltonian_label}."}

    def get_ground_state_expectations(self, hamiltonian_label: str, operators: str) -> dict:
        try:
            H = self.Hamiltonian[hamiltonian_label]
        except KeyError:
            raise Exception(f"Hamiltonian with label '{hamiltonian_label}' not found.")

        if jnp.count_nonzero(H) == 0:
            do_trace_instead = True
            do_projection_and_trace_instead = False
        else:
            do_trace_instead = False

            evals, evecs = np.linalg.eigh(H)
            psi = evecs[:,0]

            deg_degeneracy = int(np.sum(np.isclose(evals, evals[0])))  # Degree of degeneracy of the ground state

            if deg_degeneracy > 1:
                do_projection_and_trace_instead = True
                deg_indices = np.arange(deg_degeneracy)  # evals is ordered ascending, so these index the ground space
                projector = evecs[:, deg_indices] @ evecs[:, deg_indices].conj().T
            else:
                do_projection_and_trace_instead = False
        
        try:
            results={}
            for oplabel in operators.split(','):
                strippedlabel=oplabel.strip()

                try:
                    current_op = self.Operators[strippedlabel]
                except KeyError:
                    raise Exception(f"You defined no operator with label '{strippedlabel}'.") from None

                # Re-compute for new N if necessary: ------------------
                N_for_current_op = np.emath.logn(jnp.size(self.Xop, axis=0), jnp.size(current_op,axis=0))
                N_for_current_op = int(np.round(N_for_current_op)) # Make sure floating point operations don't lead to error

                if N_for_current_op != self.N:
                    opcode = self.operator_codes[strippedlabel]

                    try:
                        self.set_operator(strippedlabel, opcode)
                    except Exception as e:
                        raise Exception(f"Operator with label '{strippedlabel}' could not be automatically re-defined for the new spin number N={self.N}. You must set the operator again before proceeding. ")
                    
                    current_op = self.Operators[strippedlabel]

                    # Debugging:
                    N_for_current_op = np.emath.logn(jnp.size(self.Xop, axis=0), jnp.size(current_op,axis=0))
                    N_for_current_op = int(np.round(N_for_current_op))

                    if N_for_current_op == self.N:
                        pass
                    else:
                        # This should never happen.
                        raise SystemExit(f"@Human: something went wrong in re-definition of operator with label '{strippedlabel}' for new spin number N={self.N}. The operation set_operator was successful, but the new shape of the operator is not correct for the new spin number.")
                # -----------------------------------------------------

                if do_trace_instead:
                    results[strippedlabel] = jnp.real(jnp.trace(current_op) / jnp.size(self.Xop, axis=0)**self.N)  # If H=0, we take tr(rho@op) with rho the maximally mixed state
                elif do_projection_and_trace_instead:
                    results[strippedlabel] = jnp.real(1./deg_degeneracy * jnp.trace(projector @ current_op))  # If the ground state is degenerate, we take tr(rho@op) with rho the maximally mixed ground state (mixture), namely the normalized projection to the ground state subspace
                else:
                    results[strippedlabel] = self.expectation(psi, current_op)
                    
        except Exception as e:
            raise Exception("Error in obtaining expectation values. " + f'{e.__class__.__name__}:{e}')
        
        return results
        