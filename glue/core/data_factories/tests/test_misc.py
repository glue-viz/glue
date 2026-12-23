import os

from glue.core import data_factories as df
from glue.tests.helpers import requires_astropy


DATA = os.path.join(os.path.dirname(__file__), 'data')


@requires_astropy
def test_load_vot():
    # This checks that we can load a VO table which incidentally is a subset of
    # the one included in the tutorial.
    d_set = df.load_data(os.path.join(DATA, 'w5_subset.vot'))
    assert len(d_set.components) == 15


@requires_astropy
def test_load_vot_multiple_tables(tmpdir):
    # Regression test for a bug that caused VO table files with more than one
    # table to fail to load. Each table should now give one dataset.
    from astropy.io.votable.tree import VOTableFile, Resource, TableElement, Field

    votable = VOTableFile()
    resource = Resource()
    votable.resources.append(resource)
    for table_id, nrows in [('stars', 3), ('galaxies', 2)]:
        table = TableElement(votable, ID=table_id)
        resource.tables.append(table)
        table.fields.extend([Field(votable, name='ra', datatype='double'),
                             Field(votable, name='dec', datatype='double')])
        table.create_arrays(nrows)
        for i in range(nrows):
            table.array[i] = (i, -i)
    filename = tmpdir.join('two_tables.vot').strpath
    votable.to_xml(filename)

    d_set = df.load_data(filename)
    assert [d.label for d in d_set] == ['two_tables[stars]', 'two_tables[galaxies]']
    assert [d.shape for d in d_set] == [(3,), (2,)]
    assert d_set[1]['dec'].tolist() == [0, -1]
