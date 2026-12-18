use anyhow::{ensure, Context, Result};
use openvino::{Core, DeviceType, ElementType, InferRequest, PropertyKey, RwPropertyKey, Tensor};
use std::path::Path;

pub struct Runtime {
    core: Core,
    device: String,
}
impl speech_acoustic::Runtime for Runtime {
    type Graph = Graph;
    const EXT: &'static str = "xml";
    fn installed(p: &Path) -> bool {
        p.is_file() && p.with_extension("bin").is_file()
    }
    fn new(device: &str, _model_dir: &Path) -> Result<Self> {
        let mut core = Core::new()?;
        core.set_property(
            &DeviceType::from(device),
            &RwPropertyKey::HintInferencePrecision,
            "f32",
        )?;
        Ok(Self {
            core,
            device: device.into(),
        })
    }
    fn graph(&mut self, path: &Path) -> Result<Graph> {
        let weights = path.with_extension("bin");
        let model = self
            .core
            .read_model_from_file(
                path.to_str().context("IR path encoding")?,
                weights.to_str().context("weights path encoding")?,
            )
            .with_context(|| format!("Reading {}", path.display()))?;
        let compiled = self
            .core
            .compile_model(&model, DeviceType::from(self.device.as_str()))
            .with_context(|| format!("OpenVINO {}: {}", self.device, path.display()))?;
        let devices: Vec<String> = compiled
            .get_property(&PropertyKey::Other("EXECUTION_DEVICES".into()))?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        ensure!(
            !devices.is_empty()
                && devices.iter().all(|d| d == &self.device
                    || d.strip_prefix(&self.device)
                        .is_some_and(|s| s.starts_with('.'))),
            "Unexpected execution devices: {devices:?}"
        );
        let mut request = compiled.create_infer_request()?;
        let mut inputs = Vec::new();
        for i in 0..model.get_inputs_len()? {
            let port = model.get_input_by_index(i)?;
            let mut tensor = Tensor::new(port.get_element_type()?, &port.get_shape()?)?;
            tensor.get_raw_data_mut()?.fill(0);
            request.set_input_tensor_by_index(i, &tensor)?;
            inputs.push(tensor);
        }
        Ok(Graph {
            request,
            inputs,
            devices,
        })
    }
}
pub struct Graph {
    pub devices: Vec<String>,
    request: InferRequest,
    inputs: Vec<Tensor>,
}
impl speech_acoustic::Graph for Graph {
    type Tensor = OvTensor;
    fn devices(&self) -> &[String] {
        &self.devices
    }
    fn width(&self, i: usize) -> Result<usize> {
        Ok(*self
            .inputs
            .get(i)
            .context("missing input")?
            .get_shape()?
            .get_dimensions()
            .last()
            .context("missing axis")? as usize)
    }
    fn put_f32(&mut self, i: usize, data: &[f32]) -> Result<()> {
        let input = self.inputs.get_mut(i).context("missing input")?;
        ensure!(
            input.get_element_type()? == ElementType::F32 && input.get_size()? == data.len(),
            "unexpected f32 input shape"
        );
        input.get_data_mut::<f32>()?.copy_from_slice(data);
        Ok(())
    }
    fn scalar(&mut self, i: usize, v: i64) -> Result<()> {
        let input = self.inputs.get_mut(i).context("missing scalar")?;
        ensure!(
            input.get_element_type()? == ElementType::I64 && input.get_size()? == 1,
            "expected i64 scalar"
        );
        input.get_data_mut::<i64>()?[0] = v;
        Ok(())
    }
    fn infer(&mut self) -> Result<()> {
        Ok(self.request.infer()?)
    }
    fn output(&self, i: usize) -> Result<OvTensor> {
        Ok(OvTensor(self.request.get_output_tensor_by_index(i)?))
    }
    fn copy(&mut self, i: usize, other: &OvTensor) -> Result<()> {
        let other = &other.0;
        let dst = self.inputs.get_mut(i).context("missing tensor input")?;
        ensure!(
            dst.get_element_type()? == other.get_element_type()?
                && dst.get_byte_size()? == other.get_byte_size()?,
            "incompatible IR ports"
        );
        dst.get_raw_data_mut()?
            .copy_from_slice(other.get_raw_data()?);
        Ok(())
    }
    fn carry(&mut self, start: usize) -> Result<()> {
        for i in start..self.inputs.len() {
            self.copy(i, &self.output(i)?)?;
        }
        Ok(())
    }
    fn zero(&mut self, start: usize) -> Result<()> {
        for t in &mut self.inputs[start..] {
            t.get_raw_data_mut()?.fill(0);
        }
        Ok(())
    }
}
pub struct OvTensor(Tensor);
impl speech_acoustic::TensorData for OvTensor {
    fn dims(&self) -> Result<Vec<i64>> {
        Ok(self.0.get_shape()?.get_dimensions().to_vec())
    }
    fn floats(&self) -> Result<&[f32]> {
        ensure!(
            self.0.get_element_type()? == ElementType::F32,
            "expected f32 output"
        );
        Ok(self.0.get_data()?)
    }
    fn integers(&self) -> Result<&[i64]> {
        ensure!(
            self.0.get_element_type()? == ElementType::I64,
            "expected i64 output"
        );
        Ok(self.0.get_data()?)
    }
}
