"""The model builder: one neighbour normalisation over every head, on the
device its dtypes name."""

from conftest import tiny_model, tiny_statistics


def test_the_neighbour_normalisation_is_taken_over_every_head():
    """Summed counts, not the mean of the heads' means: 40 + 20 edges over
    10 + 20 receivers is 2, where the mean of 4 and 1 would be 2.5."""
    model = tiny_model(
        statistics={
            "pbe": tiny_statistics(n_edges=40, n_receivers=10),
            "mp2": tiny_statistics(n_edges=20, n_receivers=20),
        }
    )
    normalisations = {
        float(buffer)
        for name, buffer in model.named_buffers()
        if name.endswith(".neighbours")
    }
    assert normalisations == {2.0}


def test_the_model_is_built_on_the_device_its_dtypes_name():
    model = tiny_model(device="meta")
    tensors = [*model.parameters(), *model.buffers()]
    assert tensors
    assert {tensor.device.type for tensor in tensors} == {"meta"}
