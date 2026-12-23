#include "reference_unfold.h"

extern "C" void advance(double *state, const double *inputs, double dt) {
    ReferenceUnfold filter;
    ReferenceUnfold::Six desired, measured, torque, lower, upper;
    filter.captured = true;
    filter.started = -6.;
    for (int joint = 0; joint < 6; ++joint) {
        filter.reference[joint] = state[joint];
        filter.dq_ff[joint] = state[6 + joint];
        filter.entry[joint] = filter.reference[joint];
        desired[joint] = inputs[joint];
        measured[joint] = inputs[6 + joint];
        torque[joint] = inputs[12 + joint];
        lower[joint] = inputs[18 + joint];
        upper[joint] = inputs[24 + joint];
    }
    filter.step(desired, measured, torque, lower, upper, dt);
    std::copy(filter.reference.begin(), filter.reference.end(), state);
    std::copy(filter.dq_ff.begin(), filter.dq_ff.end(), state + 6);
}
