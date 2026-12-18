use anyhow::{ensure, Context, Result};
use speech_api::Device;
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

fn command(root: &Path) -> Command {
    let mut cmd = Command::new(
        root.join("runtime")
            .join(format!("speech-cuda{}", std::env::consts::EXE_SUFFIX)),
    );
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    cmd
}
/// Перечисляет GPU через нативный CUDA Runtime.
///
/// # Errors
/// Возвращает ошибку запуска или диагностику CUDA.
pub fn devices(root: &Path) -> Result<Vec<Device>> {
    let out = command(root)
        .arg("--devices")
        .output()
        .context("Установите speech-cuda в cuda/runtime и библиотеки NVIDIA TensorRT и CUDA")?;
    ensure!(
        out.status.success(),
        "CUDA {:?}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?
        .lines()
        .enumerate()
        .map(|(i, name)| Device {
            id: format!("CUDA.{i}"),
            label: format!("GPU {i} · {name}"),
        })
        .collect())
}

pub struct Runtime {
    root: PathBuf,
    index: u32,
}
impl speech_acoustic::Runtime for Runtime {
    type Graph = Graph;
    const EXT: &'static str = "onnx";
    fn new(device: &str, dir: &Path) -> Result<Self> {
        let index = device
            .strip_prefix("CUDA.")
            .context("expected CUDA.N")?
            .parse()?;
        let root = dir
            .ancestors()
            .nth(3)
            .context("missing backends directory")?
            .join("cuda");
        Ok(Self { root, index })
    }
    fn graph(&mut self, path: &Path) -> Result<Graph> {
        let mut child = command(&self.root)
            .arg(self.index.to_string())
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("CUDA: {}", path.display()))?;
        let mut g = Graph {
            tx: child.stdin.take().context("stdin")?,
            rx: BufReader::new(child.stdout.take().context("stdout")?),
            child,
            inputs: vec![],
            outputs: vec![],
            devices: vec![format!("CUDA.{}", self.index)],
        };
        g.inputs =
            read_ports(&mut g.rx).with_context(|| format!("TensorRT: {}", path.display()))?;
        Ok(g)
    }
}
pub struct Graph {
    child: Child,
    tx: ChildStdin,
    rx: BufReader<ChildStdout>,
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    devices: Vec<String>,
}
impl Drop for Graph {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
#[derive(Clone)]
pub struct Tensor {
    dims: Vec<i64>,
    data: Data,
}
#[derive(Clone)]
enum Data {
    F(Vec<f32>),
    I(Vec<i64>),
}
impl Tensor {
    fn bytes(&mut self) -> &mut [u8] {
        match &mut self.data {
            Data::F(v) => bytemuck::cast_slice_mut(v),
            Data::I(v) => bytemuck::cast_slice_mut(v),
        }
    }
}
impl speech_acoustic::TensorData for Tensor {
    fn dims(&self) -> Result<Vec<i64>> {
        Ok(self.dims.clone())
    }
    fn floats(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(v),
            _ => anyhow::bail!("expected FP32"),
        }
    }
    fn integers(&self) -> Result<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(v),
            _ => anyhow::bail!("expected INT64"),
        }
    }
}
fn line(r: &mut impl BufRead) -> Result<String> {
    let mut s = String::new();
    ensure!(r.read_line(&mut s)? > 0, "CUDA worker stopped");
    ensure!(!s.starts_with("ERROR"), "{}", s.trim());
    Ok(s)
}
fn read_ports(r: &mut impl BufRead) -> Result<Vec<Tensor>> {
    let count: usize = line(r)?.trim().parse()?;
    ensure!((1..=4096).contains(&count), "invalid port count");
    (0..count)
        .map(|_| {
            let s = line(r)?;
            let mut fields = s.split_whitespace();
            let ty = fields.next().context("missing dtype")?;
            let dims = fields.map(str::parse).collect::<Result<Vec<i64>, _>>()?;
            let n = dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
                .context("dynamic or invalid shape")?;
            ensure!(n <= 134217728, "oversized tensor");
            let data = match ty {
                "f" => Data::F(vec![0.; n]),
                "i" => Data::I(vec![0; n]),
                _ => anyhow::bail!("unsupported dtype {ty}"),
            };
            Ok(Tensor { dims, data })
        })
        .collect()
}
impl Graph {
    fn input(&mut self, i: usize) -> Result<&mut Tensor> {
        self.inputs.get_mut(i).context("missing input")
    }
}
impl speech_acoustic::Graph for Graph {
    type Tensor = Tensor;
    fn devices(&self) -> &[String] {
        &self.devices
    }
    fn width(&self, i: usize) -> Result<usize> {
        Ok((*self
            .inputs
            .get(i)
            .and_then(|t| t.dims.last())
            .context("missing axis")?)
        .try_into()?)
    }
    fn put_f32(&mut self, i: usize, data: &[f32]) -> Result<()> {
        let Data::F(v) = &mut self.input(i)?.data else {
            anyhow::bail!("expected FP32")
        };
        ensure!(v.len() == data.len(), "wrong input size");
        v.copy_from_slice(data);
        Ok(())
    }
    fn scalar(&mut self, i: usize, value: i64) -> Result<()> {
        let Data::I(v) = &mut self.input(i)?.data else {
            anyhow::bail!("expected INT64")
        };
        ensure!(v.len() == 1, "expected scalar");
        v[0] = value;
        Ok(())
    }
    fn infer(&mut self) -> Result<()> {
        for t in &mut self.inputs {
            self.tx.write_all(t.bytes())?;
        }
        self.tx.flush()?;
        let mut outputs = read_ports(&mut self.rx)?;
        for t in &mut outputs {
            self.rx.read_exact(t.bytes())?;
        }
        self.outputs = outputs;
        Ok(())
    }
    fn output(&self, i: usize) -> Result<Tensor> {
        self.outputs.get(i).cloned().context("missing output")
    }
    fn copy(&mut self, i: usize, t: &Tensor) -> Result<()> {
        let dst = self.input(i)?;
        ensure!(
            match (&dst.data, &t.data) {
                (Data::F(a), Data::F(b)) => a.len() == b.len(),
                (Data::I(a), Data::I(b)) => a.len() == b.len(),
                _ => false,
            },
            "incompatible ports"
        );
        dst.data.clone_from(&t.data);
        Ok(())
    }
    fn carry(&mut self, start: usize) -> Result<()> {
        for i in start..self.inputs.len() {
            self.copy(i, &self.output(i)?)?;
        }
        Ok(())
    }
    fn zero(&mut self, start: usize) -> Result<()> {
        for t in self.inputs.iter_mut().skip(start) {
            t.bytes().fill(0);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ports() -> Result<()> {
        let mut ports = read_ports(&mut &b"2\nf 1 4 768\ni 1\n"[..])?;
        assert_eq!(ports[0].bytes().len(), 4 * 768 * 4);
        assert_eq!(ports[1].bytes().len(), 8);
        for bad in ["1\nf -1\n", "ERROR driver\n", "1\nx 3\n", "1\n"] {
            assert!(read_ports(&mut bad.as_bytes()).is_err());
        }
        Ok(())
    }
    #[test]
    fn absent_worker() {
        assert!(devices(Path::new("missing-cuda-test")).is_err());
    }
}
