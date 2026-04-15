from ..broom_tremor import broom_tremor, contact_strength_distribution
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

def test_contact_strength_distribution():
    assert_allclose(contact_strength_distribution(0., 1.e-6, 1.e-5), 1.e-6)
    assert_allclose(contact_strength_distribution(1., 1.e-6, 1.e-5), 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(-1., 1.e-6, 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(2., 1.e-6, 1.e-5)
    with pytest.raises(AssertionError):
        contact_strength_distribution(1., 1.e-4, 1.e-5)
    
    a_min = 1.e-6
    a_max = 2.e-5
    
    def f(x):
        return x**-2
    
    c = 1./quad(f, a_min, a_max)[0]
    
    def f2(x):
        return c*quad(f, a_min, x)[0] - 0.5
    
    assert_allclose(brentq(f2, a_min, a_max), contact_strength_distribution(0.5, a_min, a_max), atol=1.e-10, rtol=1.e-8)