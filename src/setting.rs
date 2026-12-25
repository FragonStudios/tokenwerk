use crate::models::Model;
use crate::rounds::{Copying, Guessing, Writing};
use std::fmt::{Display, Formatter, Result as Shown};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const FORM: &str =
    "usual, shipped or guesses:confidence-confidence to go on:alone:agreed:copied/groups:megabytes";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reading {
    Usual,
    Exact,
    Rounded {
        twice: usize,
        megabytes: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Asked {
    Usual,
    Shipped,
    Own {
        guesses: usize,
        keep: Option<f32>,
        go_on: Option<f32>,
        copying: Option<Repeated>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Repeated {
    pub alone: usize,
    pub agreed: usize,
    pub most: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setting {
    pub writing: Asked,
    pub reading: Reading,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Turned {
    pub knob: &'static str,
    pub shipped: usize,
    pub now: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Usual {
    pub shipped: Writing,
    pub now: Writing,
    pub knobs: Vec<Turned>,
}

impl Usual {
    pub fn untuned(shipped: Writing) -> Self {
        Self {
            shipped,
            now: shipped,
            knobs: Vec::new(),
        }
    }
}

impl Display for Guessing {
    fn fmt(&self, f: &mut Formatter) -> Shown {
        write!(f, "{}:{:.3}-{:.3}", self.most, self.keep, self.go_on)
    }
}

impl Display for Writing {
    fn fmt(&self, f: &mut Formatter) -> Shown {
        let Writing { guessing, copying } = self;
        let Copying {
            alone,
            agreed,
            most,
            ..
        } = copying;
        write!(f, "{guessing}:{alone}:{agreed}:{most}")
    }
}

fn limit(text: &str) -> Res<f32> {
    match text.parse()? {
        limit if (0.0..).contains(&limit) => Ok(limit),
        _ => Err(format!("{text} is no confidence").into()),
    }
}

impl Asked {
    fn read(writing: &str) -> Res<Self> {
        match writing {
            "usual" => return Ok(Self::Usual),
            "shipped" => return Ok(Self::Shipped),
            _ => (),
        }
        let parts: Vec<&str> = writing.split(':').collect();
        let sure = parts.get(1).map(|sure| match sure.split_once('-') {
            Some((keep, go_on)) => (keep, Some(go_on)),
            None => (*sure, None),
        });
        let copying = match parts[..] {
            [_, _, alone, ref rest @ ..] if rest.len() < 3 => Some(Repeated {
                alone: alone.parse()?,
                agreed: rest.first().map_or(Ok(0), |v| v.parse())?,
                most: rest.get(1).map(|v| v.parse()).transpose()?,
            }),
            [_] | [_, _] => None,
            _ => return Err("too many numbers for writing".into()),
        };
        Ok(Self::Own {
            guesses: parts[0].parse()?,
            keep: sure.map(|(keep, _)| limit(keep)).transpose()?,
            go_on: sure.and_then(|(_, go_on)| go_on).map(limit).transpose()?,
            copying,
        })
    }
}

impl Setting {
    pub fn read(setting: &str) -> Res<Self> {
        let named = |e: Box<dyn std::error::Error>| format!("{setting}: {e}, a setting is {FORM}");
        let (writing, reading) = setting.split_once('/').unwrap_or((setting, ""));
        let reading: Vec<&str> = reading.split(':').collect();
        let reading = match reading[..] {
            [] | [""] => Reading::Usual,
            ["exact"] => Reading::Exact,
            [twice, ref megabytes @ ..] if megabytes.len() < 2 => Reading::Rounded {
                twice: twice.parse().map_err(|_| named("no groups".into()))?,
                megabytes: match megabytes.first().map(|v| v.parse()) {
                    None => None,
                    Some(Ok(1..)) => megabytes[0].parse().ok(),
                    Some(_) => {
                        return Err(named("a product needs at least one megabyte".into()).into());
                    }
                },
            },
            _ => return Err(named("too many numbers for reading".into()).into()),
        };
        Ok(Self {
            writing: Asked::read(writing).map_err(named)?,
            reading,
        })
    }

    pub fn turn(&self, m: &mut dyn Model, usual: &Usual) -> Res<()> {
        let is_shipped = self.writing == Asked::Shipped;
        let value = |k: &Turned| if is_shipped { k.shipped } else { k.now };
        let mut all = usual.knobs.iter();
        all.try_for_each(|own| m.turn(own.knob, value(own)))
    }

    pub fn over(&self, usual: &Usual) -> Res<Writing> {
        let Asked::Own {
            guesses,
            keep,
            go_on,
            copying,
        } = self.writing
        else {
            return Ok(match self.writing {
                Asked::Shipped => usual.shipped,
                _ => usual.now,
            });
        };
        let own = usual.now;
        let guessing = Guessing {
            most: guesses,
            keep: keep.unwrap_or(own.guessing.keep),
            go_on: go_on.unwrap_or(own.guessing.go_on),
        };
        let copying = match copying {
            None if guesses == 0 => Copying::OFF,
            None => own.copying,
            Some(Repeated {
                alone: 0,
                agreed: 0,
                ..
            }) => Copying::OFF,
            Some(_) if usual.shipped.copying.is_off() => {
                return Err("this model does not copy, its text could change".into());
            }
            Some(asked) => Copying {
                alone: asked.alone,
                agreed: asked.agreed,
                most: asked.most.unwrap_or(own.copying.most.max(1)),
                sure: usual.shipped.copying.sure.max(own.copying.sure),
            },
        };
        Ok(Writing { guessing, copying })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: Writing = Writing {
        guessing: Guessing {
            most: 3,
            keep: 0.2,
            go_on: 0.5,
        },
        copying: Copying {
            alone: 16,
            agreed: 4,
            most: 7,
            sure: 0.97,
        },
    };

    fn over(setting: &str, usual: &Usual) -> Res<(usize, f32, f32, Copying)> {
        let read = Setting::read(setting)?;
        assert_eq!(read.reading, Reading::Usual);
        let Writing { guessing, copying } = read.over(usual)?;
        Ok((guessing.most, guessing.keep, guessing.go_on, copying))
    }

    #[test]
    fn before_the_slash_stands_how_to_write() {
        let usual = Usual::untuned(SHIPPED);
        let read = |setting| over(setting, &usual).unwrap();
        let own = |alone, agreed, most| Copying {
            alone,
            agreed,
            most,
            sure: 0.97,
        };
        assert_eq!(read("2"), (2, 0.2, 0.5, own(16, 4, 7)));
        assert_eq!(read("3:0.4"), (3, 0.4, 0.5, own(16, 4, 7)));
        assert_eq!(read("5:0.3-0.75"), (5, 0.3, 0.75, own(16, 4, 7)));
        assert_eq!(read("0"), (0, 0.2, 0.5, Copying::OFF));
        assert_eq!(read("0:0"), (0, 0.0, 0.5, Copying::OFF));
        assert_eq!(read("3:0.225:0"), (3, 0.225, 0.5, Copying::OFF));
        assert_eq!(read("3:0.225:8").3, own(8, 0, 7));
        assert_eq!(read("0:0:20:6").3, own(20, 6, 7));
        assert_eq!(read("0:0:20:6:3").3, own(20, 6, 3));
    }

    #[test]
    fn what_is_left_out_comes_from_the_file_and_shipped_ignores_it() {
        let mut now = SHIPPED;
        now.guessing.go_on = 0.7;
        now.copying = Copying {
            alone: 8,
            agreed: 5,
            most: 4,
            sure: 0.97,
        };
        let usual = Usual {
            now,
            ..Usual::untuned(SHIPPED)
        };
        let read = |setting: &str| Setting::read(setting).unwrap().over(&usual).unwrap();
        assert_eq!(read("usual/exact"), now);
        assert_eq!(read("shipped"), SHIPPED);
        assert_eq!(read("3:0.2").guessing.go_on, 0.7);
        assert_eq!(read("3:0.2").copying, now.copying);
        assert_eq!(read(&SHIPPED.to_string()), SHIPPED);
    }

    #[test]
    fn a_model_that_does_not_copy_refuses_to() {
        let plain = Usual::untuned(Writing::PLAIN);
        for setting in ["usual", "0", "0:0", "0:0:0", "3"] {
            assert_eq!(over(setting, &plain).unwrap().3, Copying::OFF);
        }
        assert!(over("0:0:4", &plain).is_err());
        assert!(over("0:0:0:4", &plain).is_err());
    }

    #[test]
    fn behind_the_slash_stands_how_to_read() {
        let read = |setting| Setting::read(setting).unwrap().reading;
        let rounded = |twice, megabytes| Reading::Rounded { twice, megabytes };
        assert_eq!(read("0:0/"), Reading::Usual);
        assert_eq!(read("0:0/exact"), Reading::Exact);
        assert_eq!(read("3:0.225:16:4/111"), rounded(111, None));
        assert_eq!(read("usual/0:16"), rounded(0, Some(16)));
    }

    #[test]
    fn a_setting_that_says_something_else_is_refused() {
        for setting in [
            "many",
            "3:0.225:x",
            "3:-1",
            "3:NaN",
            "3:0.2-x",
            "3:0.225:1:111:8:2",
            "3/some",
            "3/111:8:1",
            "3/111:0",
            "3/exact:8",
        ] {
            assert!(Setting::read(setting).is_err(), "{setting}");
        }
    }
}
